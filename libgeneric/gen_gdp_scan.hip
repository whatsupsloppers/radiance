// gen_gdp_scan.hip -- Gated DeltaProduct's prefill chunk scan for head_k=128, head_v=64, chunk=64.
//
// The GDN chunked scan over the expanded delta-product rows (gdp_prep/gdp_kkt_solve prepare q, k, v,
// A, g and beta). libr4d's WMMA scan is fixed to head_v=128; DeltaProduct has a 64-wide value head,
// so this unit serves the same op contract at V=64. The oracle is libref/ref_gdn.cpp
// (ref_gdn_chunk_scan) and the op contract is docs/OPS.md `gdn_chunk_scan`. Per chunk of up to 64
// expanded rows of one sequence:
//
//   U  = K S^T                  W  = beta . (V - e^{g_j} . U)       V' = A W
//   O  = scale . e^{g_i} . (Q S^T) + sA V',  sA[i,j] = scale e^{g_i-g_j} Q_i.K_j  (j <= i)
//   S  = e^{g_last} S + V'^T (e^{g_last-g_j} K)
//
// Two device paths serve the one entry point:
//
//   gfx12 (gdp_chunk_scan_v64_wmma_kernel). The recurrence is separable by value column: column e
//   of S evolves from column e of V alone. So a sequence's head is split into four workgroups of
//   16 value columns each, and every chunk's products run on bf16 WMMA with f32 accumulation. The
//   state never leaves the WMMA accumulators between chunks. The products whose operands are not
//   already bf16 (S, W, V', e^{g_last-g_j} V' and sA, all f32) take each such operand as a sum of
//   two bf16 halves, x = hi + lo with lo = bf16(x - hi): an exact-bf16 operand (K, Q, A) times a
//   split one is two WMMAs, split times split three (hi.hi + hi.lo + lo.hi). That keeps ~16
//   significant bits per operand and f32 sums, so the scan stays at f32 accuracy (the reference's
//   rounding points: f32 throughout, O rounded once to bf16) rather than at bf16 accuracy, and the
//   error does not grow with the number of chunks a state crosses. No atomics and no
//   schedule-dependent reduction order: repeated runs are bit-identical.
//
//   Everything else (gfx9/gfx11, or operands not aligned for the vector loads) runs the portable
//   kernel below it, unchanged: one workgroup per (sequence, value head), thread e owning value
//   column e, f32 scalar arithmetic.
//
// The chunk algebra, the WMMA fragment layouts, the decay handling (every factor formed is <= 1)
// and the fused per-chunk structure are libr4d's r4d_gdn_chunk_scan_k128_v128_c64_bf16 (the
// Qwen GDN scan). That kernel instantiated at head_v 64 launches one workgroup per (sequence,
// head), six at nemochonk's TP4 shape, and rounds S, W, V' and sA to bf16 each chunk; measured on
// the R9700 it is ~1.8x slower than this at that shape and ~25x further from libref.
//
// Why not flash-linear-attention's split (intra-chunk work for all chunks in parallel, only the
// state recurrence sequential): that needs per-chunk W/U/state workspace proportional to rows x
// heads, and the op's declared geometry (M, head_k, head_v, chunk, scale) carries no head count, so
// a scratch hook cannot size it at declare. The column split gets the parallelism instead.
//
// State strides come from h0/ht so a padded cache is honoured; h0/ht may be f32 or f16 as the
// operand's dtype says, and both may be absent (zero state, no state write).
#include "gen_common.h"
#include "gen_plugin.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kK = 128;
constexpr int kV = 64;
constexpr int kChunk = 64;
constexpr int kThreads = 64;

struct GScanSmem {
    float    S[kK][kV];          /* recurrent state, S[d][e] */
    uint16_t sk[kChunk][kK + 2]; /* keys of the chunk, pitch 130 (bank-conflict free across rows) */
    uint16_t sA[kChunk][kChunk + 2];
    float    sg[kChunk];
    float    sbeta[kChunk];
    float    sgs[kChunk];
    float    srow[2][kChunk];
};

struct GScanMeta {
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    const uint16_t* A;
    const float*    g;
    const float*    beta;
    const void*     h0;
    uint16_t*       o;
    void*           ht;
    const int32_t*  cu;
    const int32_t*  sidx;
    long st_slot0, st_head0, st_v0, st_k0; /* h0 strides (elements) */
    long st_slot1, st_head1, st_v1, st_k1; /* ht strides (elements) */
    long sidx_stride;
    int  N, T, H, Hg, grp;
    uint32_t st_dt;
    float scale;
};

__device__ __forceinline__ float gs_state_ld(uint32_t dt, const void* p, long off) {
    if (dt == RAD_F16) return (float)((const _Float16*)p)[off];
    return ((const float*)p)[off];
}

__device__ __forceinline__ void gs_state_st(uint32_t dt, void* p, long off, float v) {
    if (dt == RAD_F16) ((_Float16*)p)[off] = (_Float16)v;
    else ((float*)p)[off] = v;
}

__global__ __launch_bounds__(kThreads) void gdp_chunk_scan_v64_kernel(GScanMeta m) {
    const int n = blockIdx.x, hv = blockIdx.y;
    if (n >= m.N || hv >= m.H) return;
    const int e = threadIdx.x;
    if (e >= kV) return;

    __shared__ GScanSmem sm;

    int bos = m.cu[n], te = m.cu[n + 1];
    if (bos < 0) bos = 0;
    if (te > m.T) te = m.T;
    if (te <= bos) return;
    const int hq = hv / m.grp;

    const long sn = m.sidx ? (long)m.sidx[(long)n * m.sidx_stride] : (long)n;
    if (sn < 0) return;

    if (m.h0) {
        const long base = sn * m.st_slot0 + (long)hv * m.st_head0;
        for (int d = 0; d < kK; ++d)
            sm.S[d][e] = gs_state_ld(m.st_dt, m.h0,
                                     base + (long)e * m.st_v0 + (long)d * m.st_k0);
    } else {
        for (int d = 0; d < kK; ++d) sm.S[d][e] = 0.0f;
    }

    const int slen = te - bos;
    for (int c0 = 0; c0 < slen; c0 += kChunk) {
        const int L = (kChunk < slen - c0) ? kChunk : (slen - c0);
        const int r0 = bos + c0;

        /* ---- load the chunk's K, A, g, beta -------------------------------------------- */
        const long kbase = (long)r0 * m.Hg * kK + (long)hq * kK;
        for (int i = 0; i < kChunk; ++i) {
            if (i < L) {
                const uint16_t* kr = m.k + kbase + (long)i * m.Hg * kK;
                sm.sk[i][e]          = kr[e];
                sm.sk[i][e + kV]     = kr[e + kV];
                const uint16_t* ar = m.A + ((long)(r0 + i) * m.H + hv) * kChunk;
                sm.sA[i][e] = (e <= i) ? ar[e] : (uint16_t)0;
            } else {
                sm.sk[i][e]      = 0;
                sm.sk[i][e + kV] = 0;
                sm.sA[i][e]      = 0;
            }
        }
        if (e < L) {
            const long hoff = (long)(r0 + e) * m.H + hv;
            sm.sg[e]    = m.g[hoff];
            sm.sbeta[e] = m.beta[hoff];
        }
        gen_lds_barrier();

        /* ---- W = beta . (V - e^g . (K S^T)) -------------------------------------------- */
        float W[kChunk];
        for (int i = 0; i < L; ++i) {
            const uint16_t* kr = &sm.sk[i][0];
            float acc = 0.0f;
            for (int d = 0; d < kK; ++d)
                acc += bf16_to_f32(kr[d]) * sm.S[d][e];
            const float ge = (float)exp((double)sm.sg[i]);
            const float vv = bf16_to_f32(m.v[((long)(r0 + i) * m.H + hv) * kV + e]);
            W[i] = sm.sbeta[i] * (vv - ge * acc);
        }

        /* ---- V' = A W, in place descending (V'[i] reads W[j] for j <= i only) --------- */
        for (int i = L - 1; i >= 0; --i) {
            const uint16_t* ar = &sm.sA[i][0];
            float acc = 0.0f;
            for (int j = 0; j <= i; ++j)
                acc += bf16_to_f32(ar[j]) * W[j];
            W[i] = acc;
        }

        /* ---- O = scale . e^{g_i} . (Q S^T) + sA V' ------------------------------------- */
        for (int i = 0; i < L; ++i) {
            const uint16_t* qr = m.q + ((long)(r0 + i) * m.Hg + hq) * kK;
            const uint16_t* ke = &sm.sk[e][0];
            float accQ = 0.0f, dot = 0.0f;
            for (int d = 0; d < kK; ++d) {
                const float qd = bf16_to_f32(qr[d]);
                accQ += qd * sm.S[d][e];
                dot  += qd * bf16_to_f32(ke[d]);
            }
            const int buf = i & 1;
            if (e <= i)
                sm.srow[buf][e] = m.scale * (float)exp((double)(sm.sg[i] - sm.sg[e])) * dot;
            gen_lds_barrier();
            float o = (m.scale * (float)exp((double)sm.sg[i])) * accQ;
            for (int j = 0; j <= i; ++j)
                o += sm.srow[buf][j] * W[j];
            m.o[((long)(r0 + i) * m.H + hv) * kV + e] = f32_to_bf16(o);
        }

        /* ---- S = e^{g_last} S + V'^T (e^{g_last - g_j} K) ------------------------------ */
        const float glast = sm.sg[L - 1];
        if (e < L) sm.sgs[e] = (float)exp((double)(glast - sm.sg[e]));
        gen_lds_barrier();
        const float el = (float)exp((double)glast);
        for (int d = 0; d < kK; ++d) {
            float s = el * sm.S[d][e];
            for (int j = 0; j < L; ++j) {
                const float gk = sm.sgs[j] * bf16_to_f32(sm.sk[j][d]);
                s += W[j] * gk;
            }
            sm.S[d][e] = s;
        }
        gen_lds_barrier();
    }

    if (m.ht) {
        const long base = sn * m.st_slot1 + (long)hv * m.st_head1;
        for (int d = 0; d < kK; ++d)
            gs_state_st(m.st_dt, m.ht, base + (long)e * m.st_v1 + (long)d * m.st_k1,
                        sm.S[d][e]);
    }
}

/* ================================================================== gfx12: WMMA, column split
 *
 * Workgroup (sequence n, value head hv, slice sl) owns value columns [16 sl, 16 sl + 16) of the
 * head's state; 4 waves, wave w owning row tile w (rows 16w..16w+15 of the chunk) and the state's
 * key tiles 2w and 2w+1. WMMA layouts (16x16x16, wave32), as libr4d's r4d_gdn_wmma.h:
 *
 *   A and B fragments: row = lane % 16, K-contiguous: elements k0 + 4*(lane>>4) + {0..3, 8..11}.
 *   C/D:               column n = lane % 16, rows m = 8*(lane>>4) + {0..7}.
 *
 * Every A or B fragment here comes through ldfrag/ldfragT/the global loaders, which share one
 * k order, so a product is right whatever order the hardware actually sums k in. Results go back
 * through LDS in the D layout, never reused as fragments in registers.
 *
 * Per chunk, three barriers:
 *   (a) U = K S^T, O^T = S Q^T, P^T = K Q^T -> sA, K^T fragments kept for (c), W -> LDS     | 1
 *   (b) V' = A W -> V' and e^{g_last-g} V' to LDS; next chunk's K staged into LDS           | 2
 *   (c) S = e^{g_last} S + K^T (e^{g_last-g} V'), state -> LDS; O^T += V'^T sA^T; store O   | 3
 * The next chunk's q, A and v are loaded into registers as soon as this chunk's copies die. */
namespace wm {

constexpr int kVS     = 16;              /* value columns a workgroup */
constexpr int kSlices = kV / kVS;        /* 4 */
constexpr int kWaves  = kChunk / 16;     /* one row tile a wave */
constexpr int kThr    = kWaves * 32;     /* 128 */
constexpr int kKP     = 132;             /* LDS row pitch of [.][128] tiles, shorts */
constexpr int kAP     = 68;              /* LDS row pitch of [.][64] tiles, shorts */

struct alignas(16) Smem {
    uint16_t k[kChunk][kKP];             /* the chunk's keys [j][d] */
    uint16_t sh[kVS][kKP], sl[kVS][kKP]; /* state S[e][d], hi and lo halves */
    uint16_t wh[kVS][kAP], wl[kVS][kAP]; /* W^T [e][j] */
    uint16_t ph[kVS][kAP], pl[kVS][kAP]; /* V'^T [e][j] */
    uint16_t dh[kVS][kAP], dl[kVS][kAP]; /* (e^{g_last-g_j} V')^T [e][j] */
    uint16_t ah[kChunk][kAP], al[kChunk][kAP];   /* sA [i][j] */
    float    g[2][kChunk], b[2][kChunk]; /* g and beta, double-buffered across chunks */
};

#if defined(__GFX12__)
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

/* A fragment from its four packed words (bf16 pairs, low half first). */
__device__ __forceinline__ v8bf mkfrag(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const u32x4 v = {a, b, c, d};
    return __builtin_bit_cast(v8bf, v);
}
__device__ __forceinline__ v8bf mkfrag2(uint2 x, uint2 y) { return mkfrag(x.x, x.y, y.x, y.y); }

__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

/* Fragment from LDS; p is already at [row = base + lane%16][k0 + 4*(lane>>4)]. */
__device__ __forceinline__ v8bf ldfrag(const uint16_t* p) {
    return mkfrag2(*(const uint2*)p, *(const uint2*)(p + 8));
}

/* The same fragment from a tile stored transposed, src[k][idx]: eight scalar reads. */
__device__ __forceinline__ v8bf ldfragT(const uint16_t* src, int idx, int k0) {
    const uint16_t* p = src + k0 * kKP + idx;
    uint32_t x[8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        x[r]     = p[r * kKP];
        x[4 + r] = p[(8 + r) * kKP];
    }
    return mkfrag(x[0] | (x[1] << 16), x[2] | (x[3] << 16), x[4] | (x[5] << 16),
                  x[6] | (x[7] << 16));
}

/* bf16 RNE of x, left in the high half of the word. */
__device__ __forceinline__ uint32_t rne_hi(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
}

/* Eight f32 values as hi and lo bf16 halves, each packed into two uint2 (four shorts each). */
struct Split8 { uint2 h0, h1, l0, l1; };
__device__ __forceinline__ Split8 split8(const float* x) {
    uint32_t h[8], l[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t hu = rne_hi(x[r]);
        h[r] = hu >> 16;
        l[r] = rne_hi(x[r] - __uint_as_float(hu)) >> 16;
    }
    Split8 s;
    s.h0 = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
    s.h1 = make_uint2(h[4] | (h[5] << 16), h[6] | (h[7] << 16));
    s.l0 = make_uint2(l[0] | (l[1] << 16), l[2] | (l[3] << 16));
    s.l1 = make_uint2(l[4] | (l[5] << 16), l[6] | (l[7] << 16));
    return s;
}

/* Eight consecutive shorts at p (8-byte aligned). */
__device__ __forceinline__ void st8(uint16_t* p, uint2 a, uint2 b) {
    *(uint2*)p       = a;
    *(uint2*)(p + 4) = b;
}
__device__ __forceinline__ void st_split(uint16_t* ph, uint16_t* pl, const float* x) {
    const Split8 s = split8(x);
    st8(ph, s.h0, s.h1);
    st8(pl, s.l0, s.l1);
}
#endif

__global__ __launch_bounds__(kThr) void gdp_chunk_scan_v64_wmma_kernel(GScanMeta m) {
#if defined(__GFX12__)
    __shared__ Smem s;

    /* One-dimensional grid (blockIdx.y on gfx12 can carry stale upper bits: gen_filter.hip). */
    const int bid = (int)blockIdx.x;
    const int sl = bid % kSlices, nh = bid / kSlices;
    const int hv = nh % m.H, n = nh / m.H;
    if (n >= m.N) return;
    const int tid = (int)threadIdx.x;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 5);    /* wave-uniform, provably */
    const int lane = tid & 31, lo = lane & 15, hi = lane >> 4;

    int bos = m.cu[n], te = m.cu[n + 1];
    if (bos < 0) bos = 0;
    if (te > m.T) te = m.T;
    const long sn = m.sidx ? (long)m.sidx[(long)n * m.sidx_stride] : (long)n;
    if (sn < 0) return;                     /* a padded row owns no state and gets no output */
    const int hq = hv / m.grp;
    const int e0 = sl * kVS;
    const int slen = te > bos ? te - bos : 0;
    const int nch = (slen + kChunk - 1) / kChunk;
    const float scale = m.scale;
    const int ir = 16 * w + lo;             /* this lane's row as a fragment row / D column */

    /* ---- the state: St[t] is key tile 2w+t, D layout [m = d][n = e] -------------------------- */
    v8f St[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int d0 = 16 * (2 * w + t) + 8 * hi;
#pragma unroll
        for (int r = 0; r < 8; ++r) St[t][r] = 0.0f;
        if (m.h0) {
            const long base = sn * m.st_slot0 + (long)hv * m.st_head0 + (long)(e0 + lo) * m.st_v0;
            if (m.st_dt == RAD_F16) {
                const _Float16* p = (const _Float16*)m.h0 + base;
#pragma unroll
                for (int r = 0; r < 8; ++r) St[t][r] = (float)p[(long)(d0 + r) * m.st_k0];
            } else {
                const float* p = (const float*)m.h0 + base;
#pragma unroll
                for (int r = 0; r < 8; ++r) St[t][r] = p[(long)(d0 + r) * m.st_k0];
            }
        }
    }
    auto put_state = [&]() {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            float x[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) x[r] = St[t][r];
            const int d0 = 16 * (2 * w + t) + 8 * hi;
            st_split(&s.sh[lo][d0], &s.sl[lo][d0], x);
        }
    };

    /* ---- global loads of one chunk's operands ------------------------------------------------- */
    /* Each operand is read off a wave-uniform base for the chunk (scalar registers) plus a 32-bit
     * per-lane offset: a 64-bit per-lane address per load costs registers the kernel does not
     * have. Rows past the chunk are clamped to its last live row, so every load is in bounds and
     * branch-free, and their values are then masked to zero. */
    const unsigned krs = (unsigned)m.Hg * kK;          /* q/k row stride, elements */
    const unsigned vrs = (unsigned)m.H * kV;           /* v/o row stride (and A's: kChunk == kV) */
    /* K, staged whole: piece p = tid + 128u is row p/16, eight keys from column 8*(p%16). */
    auto load_k = [&](int r0, int L, uint4 (&kr)[8]) {
        const uint16_t* base = m.k + ((long)r0 * m.Hg + hq) * kK + (tid & 15) * 8;
        const int j0 = tid >> 4;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = j0 + 8 * u;
            const unsigned jc = (unsigned)(j < L ? j : L - 1);
            const uint4 x = *(const uint4*)(base + jc * krs);
            const uint32_t z = j < L ? 0xffffffffu : 0u;
            kr[u] = make_uint4(x.x & z, x.y & z, x.z & z, x.w & z);
        }
    };
    auto stage_k = [&](const uint4 (&kr)[8]) {
        uint16_t* d = &s.k[tid >> 4][(tid & 15) * 8];
#pragma unroll
        for (int u = 0; u < 8; ++u)
            st8(d + 8 * u * kKP, make_uint2(kr[u].x, kr[u].y), make_uint2(kr[u].z, kr[u].w));
    };
    /* g and beta of row tid; a row past the chunk gets the last live row's g (so every e^{g_i-g_j}
     * formed with it stays finite) and beta 0. Threads past 64 load a live row and drop it. */
    auto load_gb = [&](int r0, int L, float& gr, float& br) {
        const long base = (long)r0 * m.H + hv;
        const unsigned off = (unsigned)(tid < L ? tid : L - 1) * (unsigned)m.H;
        gr = m.g[base + off];
        const float bt = m.beta[base + off];
        br = tid < L ? bt : 0.0f;
    };
    auto stage_gb = [&](int buf, float gr, float br) {
        if (tid < kChunk) {
            s.g[buf][tid] = gr;
            s.b[buf][tid] = br;
        }
    };
    /* Q fragments of row tile w, eight k steps; rows past the chunk are zero. */
    auto load_q = [&](int r0, int L, v8bf (&qf)[8]) {
        const uint16_t* base = m.q + ((long)r0 * m.Hg + hq) * kK;
        const unsigned off = (unsigned)(ir < L ? ir : L - 1) * krs + 4u * (unsigned)hi;
        const uint32_t z = ir < L ? 0xffffffffu : 0u;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint2 x = *(const uint2*)(base + off + 16 * ks);
            const uint2 y = *(const uint2*)(base + off + 16 * ks + 8);
            qf[ks] = mkfrag(x.x & z, x.y & z, y.x & z, y.y & z);
        }
    };
    /* A fragments of row tile w for the j steps js <= w, masked to the lower triangle j <= i (the
     * reference reads only that part of A). */
    auto load_a = [&](int r0, int L, v8bf (&af)[4]) {
        const uint16_t* base = m.A + ((long)r0 * m.H + hv) * kChunk;
        const unsigned off = (unsigned)(ir < L ? ir : L - 1) * vrs + 4u * (unsigned)hi;
        const uint32_t z = ir < L ? 0xffffffffu : 0u;
        /* In the diagonal block js == w, word q holds the pair j = 16w + 4hi + o + {0, 1} with
         * o = 8(q>>1) + 2(q&1), and i = 16w + lo: keep j <= i, i.e. o + {0, 1} <= lo - 4hi. The
         * blocks js < w lie wholly below the diagonal. */
        const int dl = lo - 4 * hi;
#pragma unroll
        for (int js = 0; js < 4; ++js) {
            uint32_t x[4] = {0u, 0u, 0u, 0u};
            if (js <= w) {                              /* wave-uniform */
                const uint2 a = *(const uint2*)(base + off + 16 * js);
                const uint2 b = *(const uint2*)(base + off + 16 * js + 8);
                x[0] = a.x & z; x[1] = a.y & z; x[2] = b.x & z; x[3] = b.y & z;
                if (js == w) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int o = 8 * (q >> 1) + 2 * (q & 1);
                        x[q] &= o + 1 <= dl ? 0xffffffffu : (o <= dl ? 0x0000ffffu : 0u);
                    }
                }
            }
            af[js] = mkfrag(x[0], x[1], x[2], x[3]);
        }
    };
    /* v for this lane's eight D rows 16w + 8hi + r, column e0 + lo, as bf16 pairs. */
    auto load_v = [&](int r0, int L, uint32_t (&vr)[4]) {
        const int i0 = 16 * w + 8 * hi;
        const int lim = L - i0;                     /* row i0 + r is live iff r < lim */
        const uint16_t* base = m.v + ((long)r0 * m.H + hv) * kV + e0 + lo;
        const unsigned row0 = (unsigned)i0 * vrs, last = (unsigned)(L - 1) * vrs;
        uint32_t x[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t t = base[r < lim ? row0 + (unsigned)r * vrs : last];
            x[r] = r < lim ? t : 0u;
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) vr[p] = x[2 * p] | (x[2 * p + 1] << 16);
    };

    put_state();
    uint4 kr[8];
    v8bf qf[8], af[4];
    uint32_t vr[4];
    float gr = 0.0f, br = 0.0f;
    if (nch > 0) {
        const int L0 = slen < kChunk ? slen : kChunk;
        load_k(bos, L0, kr);
        load_gb(bos, L0, gr, br);
        load_q(bos, L0, qf);
        load_a(bos, L0, af);
        load_v(bos, L0, vr);
        stage_k(kr);
        stage_gb(0, gr, br);
    }
    gen_lds_barrier();

    for (int c = 0; c < nch; ++c) {
        const int buf = c & 1;
        const int r0 = bos + c * kChunk;
        const int L = (te - r0) < kChunk ? (te - r0) : kChunk;
        const bool more = c + 1 < nch;
        const int r0n = r0 + kChunk;
        const int Ln = more ? ((te - r0n) < kChunk ? (te - r0n) : kChunk) : 0;
        if (more) {
            load_k(r0n, Ln, kr);
            load_gb(r0n, Ln, gr, br);
        }
        const float* gc = s.g[buf];

        /* ---- (a) U = K S^T (rows of tile w), O^T = S Q^T ---------------------------------- */
        v8f U, OT;
#pragma unroll
        for (int r = 0; r < 8; ++r) { U[r] = 0.0f; OT[r] = 0.0f; }
        {
            const uint16_t* kp  = &s.k[ir][4 * hi];
            const uint16_t* shp = &s.sh[lo][4 * hi];
            const uint16_t* slp = &s.sl[lo][4 * hi];
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const v8bf bh = ldfrag(shp + 16 * ks), bl = ldfrag(slp + 16 * ks);
                const v8bf ak = ldfrag(kp + 16 * ks);
                U  = mma(ak, bh, U);
                U  = mma(ak, bl, U);
                OT = mma(bh, qf[ks], OT);
                OT = mma(bl, qf[ks], OT);
                if (ks & 1) __builtin_amdgcn_sched_barrier(0);   /* bound the load hoisting */
            }
        }
        /* P^T = K Q^T for key tiles jt <= w; sA[i][j] = scale e^{g_i-g_j} P (j <= i), else 0. */
        const float gi = gc[ir];
        for (int jt = 0; jt <= w; ++jt) {
            v8f P;
#pragma unroll
            for (int r = 0; r < 8; ++r) P[r] = 0.0f;
            const uint16_t* kp = &s.k[16 * jt + lo][4 * hi];
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                P = mma(ldfrag(kp + 16 * ks), qf[ks], P);
                if ((ks & 3) == 3) __builtin_amdgcn_sched_barrier(0);
            }
            float x[8];
            const int j0 = 16 * jt + 8 * hi;
            const int lim = ir < L ? ir - j0 : -1;      /* keep j0 + r <= i, live rows only */
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float a = scale * expf(gi - gc[j0 + r]) * P[r];
                x[r] = r <= lim ? a : 0.0f;
            }
            st_split(&s.ah[ir][j0], &s.al[ir][j0], x);
        }
        __builtin_amdgcn_sched_barrier(0);
        if (more) load_q(r0n, Ln, qf);        /* this chunk's q is dead */

        /* K^T fragments for (c), read before the next chunk's keys overwrite s.k. */
        v8bf kt[2][4];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int js = 0; js < 4; ++js)
                kt[t][js] = ldfragT(&s.k[0][0], 16 * (2 * w + t) + lo, 16 * js + 4 * hi);
        __builtin_amdgcn_sched_barrier(0);

        /* W = beta (v - e^{g} U), as W^T [e][j]. */
        {
            float x[8];
            const float* gp = gc + 16 * w + 8 * hi;
            const float* bp = s.b[buf] + 16 * w + 8 * hi;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t pv = vr[r >> 1];
                const float vv = __uint_as_float((r & 1) ? (pv & 0xffff0000u) : (pv << 16));
                x[r] = bp[r] * (vv - expf(gp[r]) * U[r]);
            }
            const int i0 = 16 * w + 8 * hi;
            st_split(&s.wh[lo][i0], &s.wl[lo][i0], x);
        }
        if (more) load_v(r0n, Ln, vr);
        {
            const float f = scale * expf(gi);
#pragma unroll
            for (int r = 0; r < 8; ++r) OT[r] = f * OT[r];
        }
        const float glast = gc[L - 1];
        float gsr[8];        /* e^{g_last - g_i}; a padding row's g is g_last, so 1, masked to 0 */
        {
            const float* gp = gc + 16 * w + 8 * hi;
            const int lim = L - (16 * w + 8 * hi);
#pragma unroll
            for (int r = 0; r < 8; ++r) gsr[r] = (r < lim ? 1.0f : 0.0f) * expf(glast - gp[r]);
        }
        const float el = expf(glast);
        gen_lds_barrier();                                                   /* 1 */

        if (more) {
            stage_k(kr);
            stage_gb(buf ^ 1, gr, br);
        }

        /* ---- (b) V' = A W (rows of tile w) ------------------------------------------------- */
        {
            v8f Vp;
#pragma unroll
            for (int r = 0; r < 8; ++r) Vp[r] = 0.0f;
            const uint16_t* whp = &s.wh[lo][4 * hi];
            const uint16_t* wlp = &s.wl[lo][4 * hi];
#pragma unroll
            for (int js = 0; js < 4; ++js) {
                if (js <= w) {
                    Vp = mma(af[js], ldfrag(whp + 16 * js), Vp);
                    Vp = mma(af[js], ldfrag(wlp + 16 * js), Vp);
                }
            }
            float x[8], y[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                x[r] = Vp[r];
                y[r] = gsr[r] * Vp[r];
            }
            const int i0 = 16 * w + 8 * hi;
            st_split(&s.ph[lo][i0], &s.pl[lo][i0], x);
            st_split(&s.dh[lo][i0], &s.dl[lo][i0], y);
        }
        if (more) load_a(r0n, Ln, af);
        gen_lds_barrier();                                                   /* 2 */

        /* ---- (c) S = e^{g_last} S + K^T (gs V') ; O^T += V'^T sA^T ------------------------- */
        {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int r = 0; r < 8; ++r) St[t][r] = el * St[t][r];
            const uint16_t* dhp = &s.dh[lo][4 * hi];
            const uint16_t* dlp = &s.dl[lo][4 * hi];
#pragma unroll
            for (int js = 0; js < 4; ++js) {
                const v8bf bh = ldfrag(dhp + 16 * js), bl = ldfrag(dlp + 16 * js);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    St[t] = mma(kt[t][js], bh, St[t]);
                    St[t] = mma(kt[t][js], bl, St[t]);
                }
            }
        }
        put_state();                    /* every read of the old state finished before barrier 1 */
        {
            const uint16_t* php = &s.ph[lo][4 * hi];
            const uint16_t* plp = &s.pl[lo][4 * hi];
            const uint16_t* ahp = &s.ah[ir][4 * hi];
            const uint16_t* alp = &s.al[ir][4 * hi];
#pragma unroll
            for (int js = 0; js < 4; ++js) {
                if (js <= w) {
                    const v8bf vh = ldfrag(php + 16 * js), vl = ldfrag(plp + 16 * js);
                    const v8bf sh = ldfrag(ahp + 16 * js), sl2 = ldfrag(alp + 16 * js);
                    OT = mma(vh, sh, OT);
                    OT = mma(vh, sl2, OT);
                    OT = mma(vl, sh, OT);
                }
            }
        }
        if (ir < L) {
            uint32_t pk[4];
#pragma unroll
            for (int p = 0; p < 4; ++p)
                pk[p] = (uint32_t)f32_to_bf16(OT[2 * p]) |
                        ((uint32_t)f32_to_bf16(OT[2 * p + 1]) << 16);
            uint16_t* op = m.o + ((long)(r0 + ir) * m.H + hv) * kV + e0 + 8 * hi;
            *(uint4*)op = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
        gen_lds_barrier();                                                   /* 3 */
    }

    if (m.ht) {
        const long base = sn * m.st_slot1 + (long)hv * m.st_head1 + (long)(e0 + lo) * m.st_v1;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int d0 = 16 * (2 * w + t) + 8 * hi;
            if (m.st_dt == RAD_F16) {
                _Float16* p = (_Float16*)m.ht + base;
#pragma unroll
                for (int r = 0; r < 8; ++r) p[(long)(d0 + r) * m.st_k1] = (_Float16)St[t][r];
            } else {
                float* p = (float*)m.ht + base;
#pragma unroll
                for (int r = 0; r < 8; ++r) p[(long)(d0 + r) * m.st_k1] = St[t][r];
            }
        }
    }
#endif
}

}  // namespace wm

/* Whether every code object this library carries is gfx12: each space-separated target in
 * GEN_BUILD_TARGET starts "gfx12". Then the WMMA kernel is the only path and no device is queried. */
constexpr bool gdp_targets_all_gfx12(const char* s) {
    bool any = false, at_start = true;
    for (; *s; ++s) {
        if (*s == ' ') { at_start = true; continue; }
        if (at_start) {
            if (!(s[0] == 'g' && s[1] == 'f' && s[2] == 'x' && s[3] == '1' && s[4] == '2'))
                return false;
            at_start = false;
            any = true;
        }
    }
    return any;
}

/* Whether the WMMA kernel serves this launch: the current device is gfx12, cached per device.
 * Deliberately not derived from the stream: under the engine's AQL backend a RadStream is the
 * engine's own queue, which HIP's stream queries do not know (core/device/aql.cpp interposes only
 * the launch, copy, fill, event and sync entry points). */
bool gdp_scan_device_is_gfx12() {
#ifdef GEN_BUILD_TARGET
    if constexpr (gdp_targets_all_gfx12(GEN_BUILD_TARGET)) return true;
#endif
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    constexpr int kMaxDev = 64;
    static std::atomic<int> cache[kMaxDev];   /* 0 unknown, 1 gfx12, 2 other */
    if (dev < 0 || dev >= kMaxDev) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t pr{};
        v = (hipGetDeviceProperties(&pr, dev) == hipSuccess &&
             std::strncmp(pr.gcnArchName, "gfx12", 5) == 0) ? 1 : 2;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

}  // namespace

extern "C" int gen_rad_gdn_chunk_scan_v64(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return GEN_NO(RAD_E_INVAL);
    const RadTensor* q    = gen_opt(a, 0);
    const RadTensor* k    = gen_opt(a, 1);
    const RadTensor* v    = gen_opt(a, 2);
    const RadTensor* A    = gen_opt(a, 3);
    const RadTensor* g    = gen_opt(a, 4);
    const RadTensor* beta = gen_opt(a, 5);
    const RadTensor* h0   = gen_opt(a, 6);
    const RadTensor* cu   = gen_opt(a, 7);
    const RadTensor* o    = gen_opt(a, 8);
    const RadTensor* ht   = gen_opt(a, 9);
    const RadTensor* sidx = gen_opt(a, 10);
    if (!q || !k || !v || !A || !g || !beta || !cu || !o) return GEN_NO(RAD_E_INVAL);

    const long hk  = (long)gen_geti_or(a, "head_k", 0);
    const long hv0 = (long)gen_geti_or(a, "head_v", 0);
    const long ch  = (long)gen_geti_or(a, "chunk", 0);
    const float scale = (float)gen_getf(a, "scale", 1.0);
    if (hk != kK || hv0 != kV || ch != kChunk) return GEN_NO(RAD_E_UNSUPPORTED);
    if (!std::isfinite(scale)) return GEN_NO(RAD_E_INVAL);

    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        A->dtype != RAD_BF16 || o->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    if (g->dtype != RAD_F32 || beta->dtype != RAD_F32 || cu->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);
    if (sidx && sidx->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);

    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || A->rank != 3 || o->rank != 3 ||
        g->rank != 2 || beta->rank != 2 || cu->rank != 1)
        return GEN_NO(RAD_E_SHAPE);
    if (!gen_contig(q) || !gen_contig(k) || !gen_contig(v) || !gen_contig(A) ||
        !gen_contig(g) || !gen_contig(beta) || !gen_contig(o))
        return GEN_NO(RAD_E_STRIDE);
    if (cu->shape[0] < 2 || cu->shape[0] - 1 > INT32_MAX) return GEN_NO(RAD_E_SHAPE);

    const long T  = (long)q->shape[0];
    const long Hg = (long)q->shape[1];
    const long H  = (long)v->shape[1];
    if (T < 1 || T > INT32_MAX || Hg < 1 || H < 1 || H > 65535 || H % Hg != 0)
        return GEN_NO(RAD_E_SHAPE);
    if (q->shape[2] != kK || k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != kK)
        return GEN_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || v->shape[2] != kV || o->shape[0] != T || o->shape[1] != H ||
        o->shape[2] != kV)
        return GEN_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H || A->shape[2] != kChunk)
        return GEN_NO(RAD_E_SHAPE);
    if (g->shape[0] != T || g->shape[1] != H || beta->shape[0] != T || beta->shape[1] != H)
        return GEN_NO(RAD_E_SHAPE);
    if (v->shape[1] != H) return GEN_NO(RAD_E_SHAPE);
    if (ht && ht->dtype != RAD_F32 && ht->dtype != RAD_F16) return GEN_NO(RAD_E_DTYPE);
    if (h0 && h0->dtype != RAD_F32 && h0->dtype != RAD_F16) return GEN_NO(RAD_E_DTYPE);
    if (h0 && ht && h0->dtype != ht->dtype) return GEN_NO(RAD_E_DTYPE);

    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : (uint32_t)RAD_F32);
    long s0[4] = {0, 0, kK, 1}, s1[4] = {0, 0, kK, 1};
    if (h0) {
        if (h0->rank < 2) return GEN_NO(RAD_E_SHAPE);
        s0[0] = h0->stride[0];
        s0[1] = h0->stride[1];
        if (h0->rank >= 4) {
            if (h0->shape[2] != kV || h0->shape[3] != kK) return GEN_NO(RAD_E_SHAPE);
            s0[2] = h0->stride[2];
            s0[3] = h0->stride[3];
        }
        if (h0->shape[1] < H) return GEN_NO(RAD_E_SHAPE);
    }
    if (ht) {
        if (ht->rank < 2) return GEN_NO(RAD_E_SHAPE);
        s1[0] = ht->stride[0];
        s1[1] = ht->stride[1];
        if (ht->rank >= 4) {
            if (ht->shape[2] != kV || ht->shape[3] != kK) return GEN_NO(RAD_E_SHAPE);
            s1[2] = ht->stride[2];
            s1[3] = ht->stride[3];
        }
        if (ht->shape[1] < H) return GEN_NO(RAD_E_SHAPE);
    }

    const long N = (long)cu->shape[0] - 1;
    if (N < 1 || N > INT32_MAX) return GEN_NO(RAD_E_SHAPE);
    long sidx_stride = 1;
    if (sidx) {
        if (sidx->rank < 1 || sidx->shape[0] < N) return GEN_NO(RAD_E_SHAPE);
        sidx_stride = sidx->rank >= 2 ? sidx->stride[0] : 1;
        if (sidx_stride < 1) return GEN_NO(RAD_E_STRIDE);
    }

    GScanMeta m{};
    m.q = (const uint16_t*)q->data;
    m.k = (const uint16_t*)k->data;
    m.v = (const uint16_t*)v->data;
    m.A = (const uint16_t*)A->data;
    m.g = (const float*)g->data;
    m.beta = (const float*)beta->data;
    m.h0 = h0 ? h0->data : nullptr;
    m.o = (uint16_t*)o->data;
    m.ht = ht ? ht->data : nullptr;
    m.cu = (const int32_t*)cu->data;
    m.sidx = sidx ? (const int32_t*)sidx->data : nullptr;
    m.st_slot0 = s0[0]; m.st_head0 = s0[1]; m.st_v0 = s0[2]; m.st_k0 = s0[3];
    m.st_slot1 = s1[0]; m.st_head1 = s1[1]; m.st_v1 = s1[2]; m.st_k1 = s1[3];
    m.sidx_stride = sidx_stride;
    m.N = (int)N;
    m.T = (int)T;
    m.H = (int)H;
    m.Hg = (int)Hg;
    m.grp = (int)(H / Hg);
    m.st_dt = st_dt;
    m.scale = scale;

    /* The WMMA kernel's vector loads and stores: q and A eight bytes at a time, k and o sixteen. */
    const bool vec_ok = gen_aligned(q->data, 8) && gen_aligned(A->data, 8) &&
                        gen_aligned(k->data, 16) && gen_aligned(o->data, 16);
    if (vec_ok && N * H * wm::kSlices <= INT32_MAX && gdp_scan_device_is_gfx12())
        return GEN_EMIT(s, wm::gdp_chunk_scan_v64_wmma_kernel,
                        dim3((unsigned)(N * H * wm::kSlices)), dim3(wm::kThr), 0, m);
    return GEN_EMIT(s, gdp_chunk_scan_v64_kernel, dim3((unsigned)N, (unsigned)H), dim3(kThreads),
                    0, m);
}
