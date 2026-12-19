// R3D -- DeepSeek-V4.1's sparse indexer (worker H's ledger): index_score, index_candidates and
// index_topk, ported from libr4d/r4d_ds41_sparse.hip. Each kernel rounds where its libref function
// does (libref/ref_sparse_kv.cpp) and sums in libref's order, so the outputs are libref's bits.
//
// Disclosed departures from the r4d source:
//  * The chained-launch path (CH template, r4d_chain.h, the "chain" arg, the RAD_CHAIN_KARG_OFF
//    assert) is dropped: the r3d plugin does not issue chained launches. Kernel bodies unchanged.
//  * index_score's WMMA prefill form (ds41_index_score_wm_kernel, > 48 rows) is dropped: the
//    scalar kernel serves every height. r4d documents the WMMA form's only semantic difference as
//    the dot's summation order (kbench tolerance); the scalar kernel IS libref's order, so every
//    geometry now returns libref's bits. A perf follow-up at prefill heights, not a correctness gap.
//  * attn_sparse_sink (the op's attention kernel) is NOT in this worker's ledger and is not ported.
//
// Block-scaled E4M3 caches (index_score key_format e4m3_ue8m0_32; rad_kv_fp8.h) are widened as
// they are read to the very bf16 words a bf16 cache holds for an exact entry (code x scale is
// exact), and everything after the read is the bf16 form's.
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"
#include "r3d_plugin.h"
#include "rad_kv_fp8.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

/* The dynamic shared memory of this unit: index_score's HS > 1 head partials, [H][EPB] floats. */
extern __shared__ __align__(16) unsigned char r3d_ds41_sparse_dyn[];

namespace {

/* The launch r4d_emit gives, with a dynamic-LDS byte count: status from hipGetLastError, returned
 * straight from the body. */
#define SPARSE_EMIT(stream, kern, grid, block, lds, ...)                                        \
    do {                                                                                        \
        kern<<<grid, block, (size_t)(lds), (hipStream_t)stream>>>(__VA_ARGS__);                 \
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;                               \
    } while (0)

constexpr float kDsInf = __builtin_huge_valf();

/* ================================================================== scalar helpers */

/* rad_f32_to_bf16 (abi/rad_plugin.h): NaN quieted, everything else to nearest even. */
__device__ __forceinline__ uint32_t ds_bf16_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x0040u) & 0xffffu;
    return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
}
__device__ __forceinline__ float ds_round_bf16(float f) { return __uint_as_float(ds_bf16_bits(f) << 16); }
__device__ __forceinline__ float ds_bf(uint32_t h) { return __uint_as_float((h & 0xffffu) << 16); }

/* libref's seq_of_row: the s with cu[s] <= row < cu[s+1], by bisection. */
__device__ __forceinline__ int ds_seq_of_row(const int* cu, long cs, int S, long row) {
    int lo = 0, hi = S;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if ((long)cu[(long)mid * cs] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* An order-preserving image of a float with -0 folded onto +0 (libref's comparator calls them
 * equal). A candidate is > -inf, so its key is > 0x007fffff; 0 marks "not a candidate". */
__device__ __forceinline__ uint32_t ds_key(float v) {
    const uint32_t u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* ================================================================== block-scaled E4M3 entries
 *
 * rad_kv_fp8.h's entries: n E4M3 codes, then a scale byte a block (the index keys: a power of two
 * a block of 32, index_score key_format e4m3_ue8m0_32), zeros to 16 bytes. A value is code x
 * scale in f32, exact, and its bf16 is the product's high half, so a widened entry is bit for bit
 * the bf16 cache's row. */
constexpr int kDsIdxScales = 128;                    /* the index entry's scale bytes start here */

/* Two E4M3 codes (bytes 0,1 or, HI, 2,3 of c) to f32 (v_cvt_pk_f32_fp8, exact). */
template <bool HI>
__device__ __forceinline__ float2 ds_e4m3x2(uint32_t c) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    const auto v = __builtin_amdgcn_cvt_pk_f32_fp8((int)c, HI);
    return make_float2(v[0], v[1]);
#else
    const uint32_t s = HI ? 16u : 0u;
    return make_float2(rad_kvf_e4m3((uint8_t)(c >> s)), rad_kvf_e4m3((uint8_t)(c >> (s + 8u))));
#endif
}
__device__ __forceinline__ float ds_ue8m0s(uint32_t b) { return __uint_as_float((b & 0xffu) << 23); }

/* ================================================================== index_score */

struct DsScoreArgs {
    const uint16_t* q;
    const uint16_t* w;
    const uint16_t* kc;
    const int* bt;
    const int* pos;
    const int* cu;
    float* sc;
    long qr, wr, wc, btr, btc, nblk, ps, cs, sr, scs, row0;
    int nbt, S, M, Mv, C, H, ratio, cbs, slot;     /* slot: cache elements (KF8: bytes) a slot */
    float wscale;
};

/* Entry j's key at block blk: bf16 elements, or (KF8) the E4M3 entry's bytes. */
template <bool KF8>
__device__ __forceinline__ const uint16_t* ds_iptr(const DsScoreArgs& a, long blk, long j) {
    const long off = (blk * a.cbs + (j * a.ratio) % a.cbs) * (long)a.slot;
    return KF8 ? (const uint16_t*)((const unsigned char*)a.kc + off) : a.kc + off;
}

/* One thread an entry; HS waves of a block share 32 entries, each wave a slice of the heads (its
 * q then uniform, read through scalar loads). A thread holds its key as 128 floats. */
template <int HS, bool KF8>
__global__ __launch_bounds__(256) void ds41_index_score_kernel(DsScoreArgs a) {
    constexpr int DM = 128, EPB = 256 / HS;
    float* part = (float*)r3d_ds41_sparse_dyn;      /* [H][EPB], HS > 1 */
    /* The wave index through readfirstlane, so a wave's head slice (and its q) is provably uniform
     * and q stays in scalar loads. */
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int grp = wave / HS, sub = wave % HS;
    const int e = grp * 32 + lane;
    const long jb = (long)blockIdx.x * EPB, j = jb + e;
    const int hp = (a.H + HS - 1) / HS, h0 = sub * hp, h1 = min(a.H, h0 + hp);
    for (long m = blockIdx.y; m < a.M; m += gridDim.y) {
        float* srow = a.sc + m * a.sr;
        const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        if (jb >= reach) {                          /* block-uniform: no key in this block */
            if (sub == 0 && j < a.C) srow[j * a.scs] = -kDsInf;
            continue;
        }
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        const uint16_t* kp = nullptr;
        if (j < a.C && j < reach) {
            const long col = (j * a.ratio) / a.cbs;
            if (col < a.nbt) {
                const long blk = a.bt[(long)s * a.btr + col * a.btc];
                if (blk >= 0 && blk < a.nblk)
                    kp = ds_iptr<KF8>(a, blk, j);
            }
        }
        float acc = 0.0f;
        if (kp) {
            float k[DM];
            if constexpr (KF8) {
                /* 128 codes, then a power-of-two scale a block of 32: code x scale, the bf16 value */
                const unsigned char* b = (const unsigned char*)kp;
                const uint32_t s4 = *(const uint32_t*)(b + kDsIdxScales);
#pragma unroll
                for (int c = 0; c < DM / 16; ++c) {
                    const uint4 v = *(const uint4*)(b + c * 16);
                    const float sc = ds_ue8m0s(s4 >> (8 * (c >> 1)));
                    const uint32_t cw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 lo = ds_e4m3x2<false>(cw[e]), hi = ds_e4m3x2<true>(cw[e]);
                        k[c * 16 + e * 4 + 0] = lo.x * sc; k[c * 16 + e * 4 + 1] = lo.y * sc;
                        k[c * 16 + e * 4 + 2] = hi.x * sc; k[c * 16 + e * 4 + 3] = hi.y * sc;
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < DM / 8; ++c) {
                    const uint4 v = *(const uint4*)(kp + c * 8);
                    k[c * 8 + 0] = bf16w_lo(v.x); k[c * 8 + 1] = bf16w_hi(v.x);
                    k[c * 8 + 2] = bf16w_lo(v.y); k[c * 8 + 3] = bf16w_hi(v.y);
                    k[c * 8 + 4] = bf16w_lo(v.z); k[c * 8 + 5] = bf16w_hi(v.z);
                    k[c * 8 + 6] = bf16w_lo(v.w); k[c * 8 + 7] = bf16w_hi(v.w);
                }
            }
            const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
            const uint16_t* wrow = a.w + m * a.wr;
            for (int h = h0; h < h1; h += 4) {
                const int nh = min(4, h1 - h);
                const uint32_t* q0 = qrow + (long)h * (DM / 2);
                const uint32_t* q1 = qrow + (long)(nh > 1 ? h + 1 : h) * (DM / 2);
                const uint32_t* q2 = qrow + (long)(nh > 2 ? h + 2 : h) * (DM / 2);
                const uint32_t* q3 = qrow + (long)(nh > 3 ? h + 3 : h) * (DM / 2);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int i = 0; i < DM / 2; ++i) {
                    const uint32_t w0 = q0[i], w1 = q1[i], w2 = q2[i], w3 = q3[i];
                    d0 = __builtin_fmaf(bf16w_lo(w0), k[2 * i], d0);
                    d1 = __builtin_fmaf(bf16w_lo(w1), k[2 * i], d1);
                    d2 = __builtin_fmaf(bf16w_lo(w2), k[2 * i], d2);
                    d3 = __builtin_fmaf(bf16w_lo(w3), k[2 * i], d3);
                    d0 = __builtin_fmaf(bf16w_hi(w0), k[2 * i + 1], d0);
                    d1 = __builtin_fmaf(bf16w_hi(w1), k[2 * i + 1], d1);
                    d2 = __builtin_fmaf(bf16w_hi(w2), k[2 * i + 1], d2);
                    d3 = __builtin_fmaf(bf16w_hi(w3), k[2 * i + 1], d3);
                }
                const float dd[4] = { d0, d1, d2, d3 };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= nh) break;
                    const int hh = h + u;
                    const float dot = ds_round_bf16(dd[u]);
                    const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                    const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                    if (HS == 1) acc = acc + c;
                    else part[hh * EPB + e] = c;
                }
            }
        }
        if (HS > 1) {
            __syncthreads();
            if (sub == 0 && kp) {
                acc = 0.0f;
                for (int hh = 0; hh < a.H; ++hh) acc = acc + part[hh * EPB + e];
            }
            __syncthreads();
        }
        if (sub == 0 && j < a.C) srow[j * a.scs] = kp ? ds_round_bf16(acc) : -kDsInf;
    }
}

/* ================================================================== exact top-k by radix select
 *
 * One block of 1024 threads selects, among n keys (0 = not a candidate), the K largest under (key
 * desc, index asc). Three histogram passes (11, 11, 10 bits) find the K-th key T and how many keys
 * equal to T are taken (`need`, the lowest-indexed ones); an emit pass then walks the keys in index
 * order with a block scan, so each taken key knows its rank. A thread folds runs of one digit into
 * a single LDS add, which keeps the first pass (most keys share their top bits) off the atomic
 * unit. Up to kDsCache keys stay in LDS after the first pass. */
constexpr int kDsSelThreads = 1024;
constexpr int kDsCache = 8192;
constexpr int kDsCacheUse = kDsCache;               /* rows up to this many keys run from LDS */

struct DsSelShared {
    uint32_t hist[2048];
    uint32_t ws[33];
    uint32_t prefix, need, total, all, digit;
};

__device__ __forceinline__ uint32_t ds_block_excl_scan(uint32_t v, uint32_t* ws, uint32_t* total) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const uint32_t inc = wave_prefix_u32(v, lane);
    if (lane == 31) ws[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        const uint32_t w = ws[lane];
        const uint32_t wi = wave_prefix_u32(w, lane);
        ws[lane] = wi - w;
        if (lane == 31) ws[32] = wi;
    }
    __syncthreads();
    const uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

/* The digit (from the top) whose cumulative count reaches `need`; updates need and total. */
__device__ __forceinline__ void ds_find_digit(DsSelShared* s, int nbins) {
    const int t = threadIdx.x;
    const uint32_t need = s->need;
    const int r0 = 2 * t, r1 = 2 * t + 1;
    const uint32_t c0 = r0 < nbins ? s->hist[nbins - 1 - r0] : 0u;
    const uint32_t c1 = r1 < nbins ? s->hist[nbins - 1 - r1] : 0u;
    uint32_t total;
    const uint32_t above = ds_block_excl_scan(c0 + c1, s->ws, &total);
    if (c0 && above < need && need <= above + c0) {
        s->digit = (uint32_t)(nbins - 1 - r0);
        s->need = need - above;
    } else if (c1 && above + c0 < need && need <= above + c0 + c1) {
        s->digit = (uint32_t)(nbins - 1 - r1);
        s->need = need - above - c0;
    }
    if (t == 0) s->total = total;
    __syncthreads();
}

template <class Get>
__device__ void ds_select(const Get& get, uint32_t n, uint32_t K, uint32_t* cache, DsSelShared* s) {
    const int t = threadIdx.x;
    for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
    if (t == 0) { s->need = K; s->prefix = 0u; s->all = 0u; }
    __syncthreads();
    {
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = get(i);
            if (cache) cache[i] = key;
            if (key) {
                const uint32_t d = key >> 21;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
    }
    __syncthreads();
    ds_find_digit(s, 2048);
    if (s->total <= K) {                            /* every candidate is taken */
        __syncthreads();
        if (t == 0) s->all = 1u;
        __syncthreads();
        return;
    }
    uint32_t prefix = s->digit;
    for (int pass = 1; pass < 3; ++pass) {
        const int shift = pass == 1 ? 10 : 0, nbits = pass == 1 ? 11 : 10, hi = shift + nbits;
        const uint32_t mask = (1u << nbits) - 1u;
        __syncthreads();
        for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
        __syncthreads();
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = cache ? cache[i] : get(i);
            if (key && (key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & mask;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
        __syncthreads();
        ds_find_digit(s, 1 << nbits);
        prefix = (prefix << nbits) | s->digit;
    }
    __syncthreads();
    if (t == 0) s->prefix = prefix;
    __syncthreads();
}

/* Walks the keys in index order: emit(i, take, out) for every i < n, `out` the taken key's rank in
 * index order; then finish(count taken). */
template <class Get, class Emit, class Finish>
__device__ void ds_emit(const Get& get, uint32_t n, const uint32_t* cache, DsSelShared* s,
                        const Emit& emit, const Finish& finish) {
    const bool all = s->all != 0u;
    const uint32_t T = all ? 0u : s->prefix, need = all ? 0u : s->need;
    uint32_t base_gt = 0u, base_eq = 0u;
    for (uint32_t i0 = 0; i0 < n; i0 += kDsSelThreads) {
        const uint32_t i = i0 + threadIdx.x;
        const uint32_t key = i < n ? (cache ? cache[i] : get(i)) : 0u;
        const uint32_t gt = key > T ? 1u : 0u;
        const uint32_t eq = (T != 0u && key == T) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = ds_block_excl_scan(gt | (eq << 16), s->ws, &tot);
        const uint32_t eq_rank = base_eq + (ex >> 16);
        const bool take = gt || (eq && eq_rank < need);
        const uint32_t out = base_gt + (ex & 0xffffu) + min(eq_rank, need);
        if (i < n) emit(i, take, out);
        base_gt += tot & 0xffffu;
        base_eq += tot >> 16;
    }
    finish(base_gt + min(base_eq, need));
}

/* ------------------------------------------------------------------ index_topk */
/* keep: index_candidates' bits, a bit a block of `block` positions (bshift = log2(block) when
 * block is a power of two, else -1). */
struct DsTopkArgs {
    const float* sc;
    const int* keep;
    const int* pos;
    int* sel;
    long sr, scs, kr, kcs, ps, selr, selc;
    int M, C, K, ratio, block, bshift;
};

__device__ __forceinline__ long ds_topk_reach(const DsTopkArgs& a, long m) {
    long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
    if (reach > a.C) reach = a.C;
    return reach < 0 ? 0 : reach;
}

/* The key of position j0 + i of a row: not a candidate outside keep's blocks or at -inf (or NaN). */
struct DsTopkKey {
    const float* row;
    const int* krow;
    long scs, kcs, j0;
    int block, bshift;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        const long j = j0 + (long)i;
        if (krow) {
            const uint32_t b = bshift >= 0 ? (uint32_t)j >> bshift : (uint32_t)j / (uint32_t)block;
            if (!(((uint32_t)krow[(long)(b >> 5) * kcs] >> (b & 31u)) & 1u)) return 0u;
        }
        const float v = row[j * scs];
        return v > -kDsInf ? ds_key(v) : 0u;
    }
};

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_kernel(DsTopkArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const uint32_t n = (uint32_t)ds_topk_reach(a, m);
        const DsTopkKey get{ a.sc + m * a.sr, a.keep ? a.keep + m * a.kr : nullptr, a.scs, a.kcs, 0,
                             a.block, a.bshift };
        uint32_t* c = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
        ds_select(get, n, (uint32_t)a.K, c, &s);
        int* srow = a.sel + m * a.selr;
        const long selc = a.selc;
        const int K = a.K;
        ds_emit(get, n, c, &s,
                [&](uint32_t i, bool take, uint32_t out) { if (take) srow[(long)out * selc] = (int)i; },
                [&](uint32_t tot) {
                    for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
                });
        __syncthreads();
    }
}

/* The decode form over long rows. Stage 1: each (chunk, row) keeps its chunk's exact top-K as
 * (key << 32 | position), in position order, and its count. A row's winner is among its chunk's
 * K best, so stage 2's top-K over the chunks in order (position order again) is the row's. */
struct DsSplitArgs {
    DsTopkArgs t;
    unsigned long long* cand;
    int* cnt;
    int nch, chunk;
};

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_split1_kernel(DsSplitArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    const int c = blockIdx.x;
    const long m = blockIdx.y;
    const long j0 = (long)c * a.chunk;
    long n = ds_topk_reach(a.t, m) - j0;
    n = n < 0 ? 0 : (n > a.chunk ? a.chunk : n);
    const DsTopkKey get{ a.t.sc + m * a.t.sr, a.t.keep ? a.t.keep + m * a.t.kr : nullptr, a.t.scs,
                         a.t.kcs, j0, a.t.block, a.t.bshift };
    ds_select(get, (uint32_t)n, (uint32_t)a.t.K, cache, &s);
    unsigned long long* out = a.cand + (m * a.nch + c) * (long)a.t.K;
    int* cnt = a.cnt + m * a.nch + c;
    ds_emit(get, (uint32_t)n, cache, &s,
            [&](uint32_t i, bool take, uint32_t o) {
                if (take)
                    out[o] = ((unsigned long long)cache[i] << 32) |
                             (unsigned long long)(uint32_t)(j0 + (long)i);
            },
            [&](uint32_t tot) { if (threadIdx.x == 0) *cnt = (int)tot; });
}

struct DsCandKey {
    const unsigned long long* cr;
    const int* cn;
    uint32_t K;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        return (int)(i % K) < cn[i / K] ? (uint32_t)(cr[i] >> 32) : 0u;
    }
};

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_split2_kernel(DsSplitArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    for (long m = blockIdx.x; m < a.t.M; m += gridDim.x) {
        const unsigned long long* cr = a.cand + m * a.nch * (long)a.t.K;
        const uint32_t n = (uint32_t)a.nch * (uint32_t)a.t.K;
        const DsCandKey get{ cr, a.cnt + m * a.nch, (uint32_t)a.t.K };
        uint32_t* c = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
        ds_select(get, n, (uint32_t)a.t.K, c, &s);
        int* srow = a.t.sel + m * a.t.selr;
        const long selc = a.t.selc;
        const int K = a.t.K;
        ds_emit(get, n, c, &s,
                [&](uint32_t i, bool take, uint32_t out) {
                    if (take) srow[(long)out * selc] = (int)(uint32_t)(cr[i] & 0xffffffffull);
                },
                [&](uint32_t tot) {
                    for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
                });
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ index_candidates */
/* keep: a bit a block, word b / 32 of a row holding blocks [32 (b / 32), 32 (b / 32) + 32). */
struct DsCandArgs {
    const float* sc;
    const int* pos;
    int* keep;
    long sr, scs, ps, kr, kcs;
    int M, C, block, KB, ratio;
};

/* Block b's score: the max of its positions (std::max(cur, v): a NaN never replaces), +inf when
 * pinned. A -inf block is never kept, so it is not a candidate. */
struct DsBlockKey {
    const float* row;
    long scs, C, block, pin;
    __device__ __forceinline__ uint32_t operator()(uint32_t b) const {
        float bs = -kDsInf;
        const long j0 = (long)b * block;
        const long j1 = j0 + block < C ? j0 + block : C;
        for (long j = j0; j < j1; ++j) {
            const float v = row[j * scs];
            bs = bs < v ? v : bs;
        }
        if ((long)b == pin) bs = kDsInf;
        return bs > -kDsInf ? ds_key(bs) : 0u;
    }
};

static_assert(kDsSelThreads % 32 == 0, "index_candidates writes a wave's ballot as a keep word");

__global__ __launch_bounds__(kDsSelThreads) void ds41_index_candidates_kernel(DsCandArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    const long nb = ((long)a.C + a.block - 1) / a.block;
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
        const long pin = (reach >= 1 && (reach - 1) / a.block < nb) ? (reach - 1) / a.block : -1;
        const DsBlockKey get{ a.sc + m * a.sr, a.scs, a.C, a.block, pin };
        uint32_t* c = nb <= kDsCacheUse ? cache : nullptr;
        ds_select(get, (uint32_t)nb, (uint32_t)a.KB, c, &s);
        int* krow = a.keep + m * a.kr;
        const long kcs = a.kcs;
        /* ds_emit walks the blocks kDsSelThreads at a time, thread t on block i0 + t, so a wave's
         * 32 lanes hold one word's blocks and its lane 0 the word's first: the wave's ballot of
         * `take` is the word. Past the last block the lanes do not run and their bits are 0; a
         * wave whose lane 0 does not run holds no block. */
        ds_emit(get, (uint32_t)nb, c, &s,
                [&](uint32_t b, bool take, uint32_t) {
                    const uint32_t word = __builtin_amdgcn_ballot_w32(take);
                    if ((threadIdx.x & 31u) == 0u) krow[(long)(b >> 5) * kcs] = (int)word;
                },
                [&](uint32_t) {});
        __syncthreads();
    }
}

/* Linear addressing of an index operand: rank 1 by its stride, anything else only if dense. */
long lin_stride(const RadTensor& t) {
    if (t.rank == 1) return (long)t.stride[0];
    return r3d_contig(&t) ? 1 : -1;
}

bool aligned(const void* p, unsigned bytes) { return ((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0; }

constexpr int kDsChunk = 8192;                       /* index_topk's split: positions a chunk */
constexpr int kDsSplitRows = 16;                     /* ... at up to this many rows */
constexpr int kDsSplitMinChunks = 4;                 /* ... over at least this many chunks */
constexpr int kDsSplitMaxK = 2048;

/* index_candidates' keep words a row: a bit a block of `block` positions over `width`. */
long long keep_words(long long width, long long block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

int64_t topk_split_bytes(long rows, long C, long K) {
    const long nch = (C + kDsChunk - 1) / kDsChunk;
    if (rows < 1 || nch < kDsSplitMinChunks || K < 1 || K > kDsSplitMaxK) return 0;
    return (int64_t)rows * nch * K * 8 + (int64_t)rows * nch * 4 + 16;
}

template <int HS, bool KF8>
int index_score_emit(RadStream stream, const DsScoreArgs& s, dim3 grid, uint32_t lds) {
    SPARSE_EMIT(stream, (ds41_index_score_kernel<HS, KF8>), grid, dim3(256), lds, s);
    return RAD_OK;
}

int index_score_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7 || !a->t) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &w = a->t[1], &kc = a->t[2], &bt = a->t[3];
    const RadTensor &pos = a->t[4], &cu = a->t[5], &sc = a->t[6];
    const long long H = r3d_geti_or(a, "heads", 0), Dm = r3d_geti_or(a, "dim", 0);
    const long long ratio = r3d_geti_or(a, "ratio", 0);
    const long long part = r3d_geti_or(a, "row_part", -1);
    const float wscale = (float)r3d_getf(a, "wscale", 0.0);
    /* key_format e4m3_ue8m0_32: E4M3 entries (rad_kv_fp8.h), kslots bytes */
    const int kf = rad_kvf_parse(r3d_gets(a, "key_format"));
    if (kf != RAD_KVF_BF16 && kf != RAD_KVF_E4M3_UE8M0_32) return R3D_NO(RAD_E_UNSUPPORTED);
    const bool kf8 = kf == RAD_KVF_E4M3_UE8M0_32;
    const long long kslots = kf8 ? rad_kvf_bytes(kf, Dm) : Dm;
    for (int i = 0; i < 7; ++i)
        if (!a->t[i].data) return R3D_NO(RAD_E_INVAL);
    if (H < 1 || Dm < 1 || ratio < 1 || Dm % ratio || kslots < 1 || kslots % ratio ||
        !std::isfinite(wscale) || q.rank != 2 ||
        q.shape[0] < 1 || q.shape[1] != H * Dm || w.rank != 2 || w.shape[0] != q.shape[0] ||
        w.shape[1] != H || kc.rank != 4 || kc.shape[1] != 1 || kc.shape[3] * ratio != kslots ||
        kc.shape[2] % ratio || bt.rank != 2 || r3d_numel(&pos) != q.shape[0] || r3d_numel(&cu) < 2 ||
        sc.rank != 2 || sc.shape[0] < 1 || (part < 0 && sc.shape[0] != q.shape[0]) || sc.shape[1] < 1)
        return R3D_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_BF16 || w.dtype != RAD_BF16 || kc.dtype != (kf8 ? RAD_F8E4M3 : RAD_BF16) ||
        bt.dtype != RAD_I32 ||
        pos.dtype != RAD_I32 || cu.dtype != RAD_I32 || sc.dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    /* This row: 128-wide keys read 16 bytes at a time, q read as bf16 pairs. */
    if (Dm != 128 || ratio > 16 || (kf8 && !rad_tensor_is_contiguous(&kc))) return R3D_NO(RAD_E_UNSUPPORTED);
    const long ps = lin_stride(pos), cs = lin_stride(cu);
    if (ps < 0 || cs < 0 || q.stride[1] != 1 || (q.stride[0] & 1) || !aligned(q.data, 4) ||
        !aligned(kc.data, 16) || q.shape[0] > INT_MAX || sc.shape[1] > INT_MAX / 2 ||
        r3d_numel(&cu) - 1 > INT_MAX || bt.shape[1] > INT_MAX || H > INT_MAX / 128)
        return R3D_NO(RAD_E_SHAPE);
    if (sc.shape[0] > INT_MAX || (part > 0 && part > (long long)INT_MAX)) return R3D_NO(RAD_E_SHAPE);
    /* A run (row_part p) scores step rows [p R, p R + R), R the score's rows: q, w and pos are read
     * from row p R on; the rows the step does not hold score -inf. */
    const long row0 = part > 0 ? (long)part * (long)sc.shape[0] : 0;
    const long Mv = row0 < (long)q.shape[0]
                        ? ((long)q.shape[0] - row0 < (long)sc.shape[0] ? (long)q.shape[0] - row0
                                                                       : (long)sc.shape[0])
                        : 0;
    const long r0 = Mv > 0 ? row0 : 0;              /* no pointer past the operands */
    DsScoreArgs s{};
    s.q = (const uint16_t*)q.data + r0 * (long)q.stride[0];
    s.w = (const uint16_t*)w.data + r0 * (long)w.stride[0];
    s.kc = (const uint16_t*)kc.data;
    s.bt = (const int*)bt.data;
    s.pos = (const int*)pos.data + r0 * ps;
    s.cu = (const int*)cu.data;
    s.sc = (float*)sc.data;
    s.row0 = row0;
    s.qr = (long)q.stride[0];
    s.wr = (long)w.stride[0];
    s.wc = (long)w.stride[1];
    s.btr = (long)bt.stride[0];
    s.btc = (long)bt.stride[1];
    s.nblk = (long)kc.shape[0];
    s.ps = ps;
    s.cs = cs;
    s.sr = (long)sc.stride[0];
    s.scs = (long)sc.stride[1];
    s.nbt = (int)bt.shape[1];
    s.S = (int)(r3d_numel(&cu) - 1);
    s.M = (int)sc.shape[0];
    s.Mv = (int)Mv;
    s.C = (int)sc.shape[1];
    s.H = (int)H;
    s.ratio = (int)ratio;
    s.cbs = (int)kc.shape[2];
    s.slot = (int)(kslots / ratio);
    s.wscale = wscale;
    /* Head split: more workgroups while the grid is short of the card. The head sum is closed in
     * head order either way, so every split gives the same bits. (r4d's WMMA prefill form is not
     * ported -- the scalar kernel serves every height; see the header comment.) */
    int HS = 1;
    while (HS < 8 && HS * 2 <= H && ((long)s.C * HS * 2 + 255) / 256 * s.M <= 1024 &&
           (long)H * (256 / (HS * 2)) * 4 <= 32768)
        HS *= 2;
    const unsigned gy = (unsigned)(s.M < 65535 ? s.M : 65535);
    const int epb = 256 / HS;
    const dim3 grid((unsigned)((s.C + epb - 1) / epb), gy);
    const uint32_t lds = HS > 1 ? (uint32_t)(H * epb * 4) : 0u;
    if (kf8) {
        switch (HS) {
            case 1: return index_score_emit<1, true>(stream, s, grid, lds);
            case 2: return index_score_emit<2, true>(stream, s, grid, lds);
            case 4: return index_score_emit<4, true>(stream, s, grid, lds);
            default: return index_score_emit<8, true>(stream, s, grid, lds);
        }
    }
    switch (HS) {
        case 1: return index_score_emit<1, false>(stream, s, grid, lds);
        case 2: return index_score_emit<2, false>(stream, s, grid, lds);
        case 4: return index_score_emit<4, false>(stream, s, grid, lds);
        default: return index_score_emit<8, false>(stream, s, grid, lds);
    }
}

int index_candidates_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &pos = a->t[1], &keep = a->t[2];
    const long long block = r3d_geti_or(a, "block", 0), kb = r3d_geti_or(a, "topk_blocks", 0);
    const long long ratio = r3d_geti_or(a, "ratio", 0);
    if (!sc.data || !pos.data || !keep.data) return R3D_NO(RAD_E_INVAL);
    if (block < 1 || kb < 1 || ratio < 1 || sc.rank != 2 || sc.shape[0] < 1 || sc.shape[1] < 1 ||
        r3d_numel(&pos) != sc.shape[0] || keep.rank != 2 || keep.shape[0] != sc.shape[0] ||
        keep.shape[1] != keep_words(sc.shape[1], block))
        return R3D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || keep.dtype != RAD_I32) return R3D_NO(RAD_E_DTYPE);
    const long ps = lin_stride(pos);
    if (ps < 0 || sc.shape[0] > INT_MAX || sc.shape[1] > INT_MAX / 2 || block > INT_MAX)
        return R3D_NO(RAD_E_SHAPE);
    DsCandArgs c{};
    c.sc = (const float*)sc.data;
    c.pos = (const int*)pos.data;
    c.keep = (int*)keep.data;
    c.sr = (long)sc.stride[0];
    c.scs = (long)sc.stride[1];
    c.ps = ps;
    c.kr = (long)keep.stride[0];
    c.kcs = (long)keep.stride[1];
    c.M = (int)sc.shape[0];
    c.C = (int)sc.shape[1];
    c.block = (int)block;
    c.KB = (int)(kb < INT_MAX ? kb : INT_MAX);
    c.ratio = (int)(ratio < INT_MAX ? ratio : INT_MAX);
    const unsigned g = (unsigned)(c.M < 65535 ? c.M : 65535);
    SPARSE_EMIT(stream, ds41_index_candidates_kernel, dim3(g), dim3(kDsSelThreads), 0u, c);
    return RAD_OK;
}

int index_topk_params(const RadArgs* a, long long* topk, long long* ratio) {
    *topk = r3d_geti_or(a, "topk", 0);
    *ratio = r3d_geti_or(a, "ratio", 0);
    return (*topk < 1 || *ratio < 1) ? RAD_E_SHAPE : RAD_OK;
}

int index_topk_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &pos = a->t[2], &sel = a->t[3];
    const RadTensor* keep = a->t[1].data ? &a->t[1] : nullptr;
    long long topk, ratio;
    if (index_topk_params(a, &topk, &ratio) != RAD_OK) return R3D_NO(RAD_E_SHAPE);
    const long long block = r3d_geti_or(a, "block", 0);
    if (!sc.data || !pos.data || !sel.data || sc.rank != 2 || sc.shape[0] < 1 ||
        r3d_numel(&pos) != sc.shape[0] || sel.rank != 2 || sel.shape[0] != sc.shape[0] ||
        sel.shape[1] != topk ||
        (keep && (block < 1 || block > INT_MAX || keep->rank != 2 || keep->shape[0] != sc.shape[0] ||
                  keep->shape[1] != keep_words(sc.shape[1], block))))
        return R3D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || sel.dtype != RAD_I32 ||
        (keep && keep->dtype != RAD_I32))
        return R3D_NO(RAD_E_DTYPE);
    const long ps = lin_stride(pos);
    if (ps < 0 || sc.shape[0] > INT_MAX || sc.shape[1] < 0 || sc.shape[1] > INT_MAX / 2 ||
        topk > INT_MAX / 2)
        return R3D_NO(RAD_E_SHAPE);
    DsTopkArgs t{};
    t.sc = (const float*)sc.data;
    t.keep = keep ? (const int*)keep->data : nullptr;
    t.pos = (const int*)pos.data;
    t.sel = (int*)sel.data;
    t.sr = (long)sc.stride[0];
    t.scs = (long)sc.stride[1];
    t.kr = keep ? (long)keep->stride[0] : 0;
    t.kcs = keep ? (long)keep->stride[1] : 0;
    t.ps = ps;
    t.selr = (long)sel.stride[0];
    t.selc = (long)sel.stride[1];
    t.M = (int)sc.shape[0];
    t.C = (int)sc.shape[1];
    t.K = (int)topk;
    t.ratio = (int)(ratio < INT_MAX ? ratio : INT_MAX);
    t.block = keep ? (int)block : 1;
    t.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)t.block) t.bshift = sh;
    /* Few rows over a long row: chunks in parallel, then one merge a row. The same selection, so
     * the same bits, as the one-block-a-row kernel. */
    const int64_t need = t.M <= kDsSplitRows ? topk_split_bytes(t.M, t.C, t.K) : 0;
    if (need > 0 && a->scratch && a->scratch_bytes >= need && aligned(a->scratch, 8)) {
        DsSplitArgs sp{};
        sp.t = t;
        sp.chunk = kDsChunk;
        sp.nch = (t.C + kDsChunk - 1) / kDsChunk;
        sp.cand = (unsigned long long*)a->scratch;
        sp.cnt = (int*)((unsigned char*)a->scratch + (int64_t)t.M * sp.nch * t.K * 8);
        const dim3 g1((unsigned)sp.nch, (unsigned)t.M), g2((unsigned)t.M), bl(kDsSelThreads);
        SPARSE_EMIT(stream, ds41_index_topk_split1_kernel, g1, bl, 0u, sp);
        SPARSE_EMIT(stream, ds41_index_topk_split2_kernel, g2, bl, 0u, sp);
        return RAD_OK;
    }
    const unsigned g = (unsigned)(t.M < 65535 ? t.M : 65535);
    SPARSE_EMIT(stream, ds41_index_topk_kernel, dim3(g), dim3(kDsSelThreads), 0u, t);
    return RAD_OK;
}

}  // namespace

extern "C" int r3d_rad_ds41_index_score(const RadArgs* a, RadStream s) {
    return index_score_body(a, s);
}
extern "C" int r3d_rad_ds41_index_candidates(const RadArgs* a, RadStream s) {
    return index_candidates_body(a, s);
}
extern "C" int r3d_rad_ds41_index_topk(const RadArgs* a, RadStream s) {
    return index_topk_body(a, s);
}
extern "C" int64_t r3d_rad_ds41_index_topk_scratch(const RadArgs* a) {
    long long topk, ratio;
    if (index_topk_params(a, &topk, &ratio) != RAD_OK) return 0;
    long long M = r3d_geti_or(a, "M", kDsSplitRows);
    if (M < 1 || M > kDsSplitRows) M = kDsSplitRows;
    return topk_split_bytes((long)M, (long)r3d_geti_or(a, "width", 0), (long)topk);
}