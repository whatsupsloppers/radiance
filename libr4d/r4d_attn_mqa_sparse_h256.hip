/* r4d_attn_mqa_sparse_h256.hip -- mqa_attn_sparse at head_dim 256: NemoChonk's sparse MQA core
 *
 * From hazyumps' parallel NemoChonk port, upstream PR #1394 (arch/mistrallarge5), with its author's design.
 *
 * (libref/ref_sdsa.cpp, nemochonk-ref/spec/attention.md §3, §5.1, §7).
 *
 * Every query row r attends, in each of its heads, to the slots slots[r, 0 .. length[r]) of a
 * cache with one K/V head: bf16 [K 256 | V 256] (kv_store at n_head_kv 1) or the 528-byte FP8 row
 * of kv_store_fp8ds (`kv_dtype` fp8_ds). No positions; a negative or out-of-range slot is skipped
 * and a row with no live slot is zero.
 *
 * Layout. One workgroup (4 waves) takes a row, a group of 16 heads and a chunk of its slot list.
 * Each 16-key tile is gathered once into LDS -- K as key rows, V transposed -- and shared by all 16
 * heads: S^T = K Q^T and O^T = V^T P^T as wave32 v_wmma_f32_16x16x16_bf16, the layout of
 * r4d_latent_mqa_wmma.h (lane L: head L % 16, keys or dims 8 (L / 16) .. + 7). Wave w owns dims
 * 64 w .. + 63 of D for both products; the four partial scores meet in LDS and every wave sums them
 * in wave order, so all four see the same scores and the same probabilities. The FP8 row's codes
 * are staged as bf16 (exact) and its four power-of-two scales applied where the reference FP8
 * kernel applies them: a wave's 64 dims lie in one 128-wide group, so its partial score is scaled
 * by that key's K group scale, and its probabilities by the V group scale before the bf16 rounding
 * ((p * sV).to(bf16) @ v_codes, sparse_mqa_triton.py; the same product as rd(p) * V-hat since sV is
 * a power of two).
 *
 * Numerics, as libref and the reference Triton kernels: f32 logits q.K * scale (Q and K bf16, the
 * products exact in the f32 WMMA sum), a base-2 online softmax, P rounded to bf16 (q's dtype) before
 * the PV product while the denominator sums the unrounded f32 P. libref rounds P against the row's
 * global maximum; here, as in the Triton kernel, against the running maximum of the tiles seen so
 * far, then the accumulator is rescaled in f32. The two differ by that rounding only.
 *
 * Split. A launch of at most kSplitRows rows (decode, a short verify) cuts each slot list into
 * chunks of `chunk` slots, one workgroup a chunk, and merges the chunks' (m, l, O) partials in a
 * second kernel in chunk order; `chunk` depends on the slot list's width alone, so a row's bits do
 * not depend on M within that band. Up to kSplitRowsWide rows (a decode batch) the chunks are
 * kWideFactor times longer, the same partial count; past that (prefill), one workgroup a row and no
 * scratch. A row's bits depend on which of the three bands its launch is in. The scratch hook sizes the partials; a launch handed too little runs
 * unsplit.
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_plugin.h"
#include "r4d_emit.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kD         = 256;             /* head_dim: K and V */
constexpr int kWaves     = 4;
constexpr int kThreads   = kWaves * 32;
constexpr int kDW        = kD / kWaves;     /* dims a wave: 64 */
constexpr int kKS        = kD * 2 + 16;     /* bytes a key row of the K tile (pad: bank spread) */
constexpr int kVS        = 48;              /* bytes a dim row of the V^T tile: 16 keys + pad */
constexpr int kItems     = 8 * (2 * kD / 8);   /* load items a tile: (key pair, 8-dim chunk) */
constexpr int kIPT       = kItems / kThreads;  /* 4 */
constexpr int kSplitRows = 16;              /* rows a launch may have and split finely */
constexpr int kSplitRowsWide = 64;          /* ... and split at all */
constexpr int kWideFactor = 4;              /* chunk length past kSplitRows, in fine chunks */
constexpr int kMaxSplits = 32;
constexpr int kMinChunk  = 64;
constexpr int kPart      = kD + 4;          /* floats a partial: O[256], m, l, pad */

static_assert(kItems % kThreads == 0, "whole load items a thread");

typedef short v8s_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

struct Meta {
    const uint16_t* q;
    const uint8_t*  kv;
    const int32_t*  slots;
    const int32_t*  len;
    uint16_t*       out;
    float*          part;
    long q_r, q_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s;
    int  rows, heads, bs, max_sel, max_slots, splits, chunk;
    float sscale;                            /* scale * log2(e) */
};

__device__ __forceinline__ v8f_t wmma_bf16(v8s_t a, v8s_t b, v8f_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ float xor16(float v) {
    const int l = (int)(threadIdx.x & 31u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ 16) << 2, __float_as_int(v)));
}

/* Eight E4M3 codes (a little-endian dword pair) as eight bf16 in four dwords. An E4M3 value has
 * at most four significant bits and is a normal f32, so the high half of its f32 bits is exactly
 * its bf16. */
__device__ __forceinline__ r4d_u32x4 fp8x8_bf16(uint2 w) {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((int)w.x, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((int)w.x, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((int)w.y, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((int)w.y, true);
    auto pk = [&](float lo, float hi) -> unsigned {
        return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    };
    return (r4d_u32x4){ pk(a[0], a[1]), pk(b[0], b[1]), pk(c[0], c[1]), pk(d[0], d[1]) };
}

/* The key row of slot-list entry k of row r, or null when the entry is past the row's live length
 * or its slot is negative or out of range. */
__device__ __forceinline__ const uint8_t* key_row(const Meta& M, int r, int k, int end) {
    if (k >= end) return nullptr;
    const int sl = M.slots[(long)r * M.sl_r + (long)k * M.sl_c];
    if (sl < 0 || sl >= M.max_slots) return nullptr;
    return M.kv + (long)(sl / M.bs) * M.kv_p + (long)(sl % M.bs) * M.kv_t;
}

template <bool FP8>
__global__ __launch_bounds__(kThreads) void mqa_sparse_h256_kernel(Meta M) {
    __shared__ __align__(16) unsigned char s_k[16 * kKS];
    __shared__ __align__(16) unsigned char s_vt[kD * kVS];
    __shared__ float4 s_x[kWaves * 2 * 32];
    __shared__ int    s_ok[16];
    __shared__ float  s_sc[FP8 ? 16 * 4 : 1];   /* a key's sK0 sK1 sV0 sV1 */

    const int tid = (int)threadIdx.x, lane = tid & 31, sl = tid >> 5;
    const int r = (int)blockIdx.x, sp = (int)blockIdx.y, hg = (int)blockIdx.z;
    const int n = lane & 15, hh = lane >> 4;
    const int head = hg * 16 + n;
    const bool hv = head < M.heads;

    const int live = min(max(M.len[(long)r * M.ln_s], 0), M.max_sel);
    const int k0 = sp * M.chunk;
    const int k1 = min(live, k0 + M.chunk);
    const int total = max(0, k1 - k0);
    const int nkt = (total + 15) / 16;

    /* Q^T fragment: head n, dims 64 sl + 16 c + 8 hh .. + 7 */
    v8s_t qf[kDW / 16];
    {
        const uint16_t* qp = M.q + (long)r * M.q_r + (long)head * M.q_h + sl * kDW + 8 * hh;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) qf[c][e] = hv ? (short)qp[c * 16 + e] : (short)0;
    }
    v8f_t o[kDW / 16];
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[c][e] = 0.0f;
    float m = -__builtin_inff(), l = 0.0f;

    /* A thread's load items all touch the same key pair (kp = tid % 8): one slot lookup each a
     * tile. Chunk ch of a key row is dims 8 ch .. + 7 of [K | V]. */
    const int kp = tid & 7;
    r4d_u32x4 pa[kIPT], pb[kIPT];
    bool oka = false, okb = false;
    float sca[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, scb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    auto fetch = [&](int kt) __attribute__((always_inline)) {
        const int k = k0 + kt * 16 + 2 * kp;
        const uint8_t* ra = key_row(M, r, k, k1);
        const uint8_t* rb = key_row(M, r, k + 1, k1);
        oka = ra != nullptr;
        okb = rb != nullptr;
        if constexpr (FP8) {
            if (tid < 8) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sca[g] = ra ? *(const float*)(ra + 2 * kD + 4 * g) : 0.0f;
                    scb[g] = rb ? *(const float*)(rb + 2 * kD + 4 * g) : 0.0f;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kIPT; ++j) {
            const int ch = (tid >> 3) + j * (kThreads / 8);
            pa[j] = pb[j] = (r4d_u32x4){ 0u, 0u, 0u, 0u };
            if constexpr (FP8) {
                if (ra) pa[j] = fp8x8_bf16(*(const uint2*)(ra + ch * 8));
                if (rb) pb[j] = fp8x8_bf16(*(const uint2*)(rb + ch * 8));
            } else {
                if (ra) pa[j] = *(const r4d_u32x4*)(ra + ch * 16);
                if (rb) pb[j] = *(const r4d_u32x4*)(rb + ch * 16);
            }
        }
    };

    if (nkt > 0) fetch(0);
    for (int kt = 0; kt < nkt; ++kt) {
        __syncthreads();                         /* the previous tile is consumed */
        if (tid < 8) {
            s_ok[2 * kp] = oka;
            s_ok[2 * kp + 1] = okb;
            if constexpr (FP8) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    s_sc[(2 * kp) * 4 + g] = sca[g];
                    s_sc[(2 * kp + 1) * 4 + g] = scb[g];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kIPT; ++j) {
            const int ch = (tid >> 3) + j * (kThreads / 8);
            if (ch < kD / 8) {
                *(r4d_u32x4*)(s_k + (2 * kp) * kKS + ch * 16)     = pa[j];
                *(r4d_u32x4*)(s_k + (2 * kp + 1) * kKS + ch * 16) = pb[j];
            } else {
                /* V^T: dim row d holds the tile's 16 keys, two a dword (key 2 kp low) */
                const int d0 = (ch - kD / 8) * 8;
                unsigned* col = (unsigned*)(s_vt + d0 * kVS) + kp;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    col[(2 * q) * (kVS / 4)]     = (pa[j][q] & 0xffffu) | (pb[j][q] << 16);
                    col[(2 * q + 1) * (kVS / 4)] = (pa[j][q] >> 16) | (pb[j][q] & 0xffff0000u);
                }
            }
        }
        __syncthreads();
        if (kt + 1 < nkt) fetch(kt + 1);

        /* ---- S^T over this wave's 64 dims: A = K tile (key n), B = Q^T (head n) */
        v8f_t sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        const unsigned char* ka = s_k + n * kKS + (sl * kDW + 8 * hh) * 2;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
            sacc = wmma_bf16(__builtin_bit_cast(v8s_t, *(const r4d_u32x4*)(ka + c * 32)), qf[c], sacc);
        if constexpr (FP8) {
#pragma unroll
            for (int e = 0; e < 8; ++e) sacc[e] *= s_sc[(8 * hh + e) * 4 + (sl >> 1)];
        }
        s_x[(sl * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
        s_x[(sl * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        __syncthreads();
        float tot[8];
#pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            const float4 a = s_x[(w * 2 + 0) * 32 + lane];
            const float4 b = s_x[(w * 2 + 1) * 32 + lane];
            const float v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = w == 0 ? v[e] : tot[e] + v[e];
        }

        /* ---- online softmax, log2 domain: head n, keys 8 hh .. + 7 here and the rest in lane ^ 16 */
        float sv[8], mx = -__builtin_inff();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sv[e] = s_ok[8 * hh + e] ? tot[e] * M.sscale : -__builtin_inff();
            mx = fmaxf(mx, sv[e]);
        }
        mx = fmaxf(mx, xor16(mx));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -__builtin_inff() ? 1.0f : ex2(m - mn);
        float ps = 0.0f;
        v8s_t pf;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float pe = sv[e] == -__builtin_inff() ? 0.0f : ex2(sv[e] - mn);
            ps += pe;
            pf[e] = (short)f32_to_bf16(FP8 ? pe * s_sc[(8 * hh + e) * 4 + 2 + (sl >> 1)] : pe);
        }
        l = l * corr + ps;
        m = mn;
        if (__builtin_amdgcn_ballot_w32(corr != 1.0f) != 0) {
#pragma unroll
            for (int c = 0; c < kDW / 16; ++c) o[c] *= corr;
        }
        /* ---- O^T += V^T P^T: A = V^T rows (dim n of the chunk), keys 8 hh .. + 7 */
        const unsigned char* va = s_vt + (sl * kDW + n) * kVS + hh * 16;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
            o[c] = wmma_bf16(__builtin_bit_cast(v8s_t, *(const r4d_u32x4*)(va + c * 16 * kVS)), pf, o[c]);
    }

    const float lt = l + xor16(l);
    if (!hv) return;
    if (M.part) {
        float* pp = M.part + (((long)r * M.heads + head) * M.splits + sp) * kPart;
#pragma unroll
        for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
            for (int e = 0; e < 8; ++e) pp[sl * kDW + c * 16 + 8 * hh + e] = o[c][e];
        if (sl == 0 && hh == 0) {
            pp[kD] = m;
            pp[kD + 1] = lt;
        }
        return;
    }
    const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;
    uint16_t* op = M.out + (long)r * M.o_r + (long)head * M.o_h + sl * kDW + 8 * hh;
#pragma unroll
    for (int c = 0; c < kDW / 16; ++c)
#pragma unroll
        for (int e = 0; e < 8; ++e) op[c * 16 + e] = f32_to_bf16(o[c][e] * inv);
}

/* The split partials of a (row, head) merged in chunk order: one thread a dim. */
__global__ __launch_bounds__(kD) void mqa_sparse_h256_merge(Meta M) {
    const int r = (int)blockIdx.x, head = (int)blockIdx.y, d = (int)threadIdx.x;
    const float* pp = M.part + ((long)r * M.heads + head) * M.splits * kPart;
    float mx = -__builtin_inff();
    for (int s = 0; s < M.splits; ++s) mx = fmaxf(mx, pp[(long)s * kPart + kD]);
    float acc = 0.0f, den = 0.0f;
    if (mx != -__builtin_inff()) {
        for (int s = 0; s < M.splits; ++s) {
            const float ms = pp[(long)s * kPart + kD];
            if (ms == -__builtin_inff()) continue;
            const float w = ex2(ms - mx);
            den += pp[(long)s * kPart + kD + 1] * w;
            acc += pp[(long)s * kPart + d] * w;
        }
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    M.out[(long)r * M.o_r + (long)head * M.o_h + d] = f32_to_bf16(acc * inv);
}

/* [M, heads, D] or packed [M, heads * D] bf16, unit innermost stride (libref parse_head_mat) */
bool head_mat(const RadTensor* t, long rows, long heads, long* rs, long* hs) {
    if (!t || t->dtype != RAD_BF16 || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != kD || t->stride[2] != 1 ||
            t->stride[1] < kD || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * kD || t->stride[1] != 1 || t->stride[0] < heads * kD) return false;
        *rs = (long)t->stride[0];
        *hs = kD;
        return true;
    }
    return false;
}

/* The chunk a split launch cuts a slot list of `max_sel` into: at most kMaxSplits chunks of a
 * multiple of 16 slots, at least kMinChunk. A function of the list's width alone. */
int split_chunk(long max_sel) {
    long c = (max_sel + kMaxSplits - 1) / kMaxSplits;
    c = (c + 15) / 16 * 16;
    return (int)std::max<long>(c, kMinChunk);
}

} /* namespace */

extern "C" int64_t r4d_rad_mqa_attn_sparse_h256_scratch(const RadArgs* a) {
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    long rows = (long)r4d_geti_or(a, "M", 0);
    if (rows <= 0 && r4d_opt(a, 0)) rows = (long)r4d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long parts = std::max<long>(std::min<long>(rows, kSplitRows) * kMaxSplits,
                                      std::min<long>(rows, kSplitRowsWide) * (kMaxSplits / kWideFactor));
    return (int64_t)parts * heads * kPart * 4;
}

extern "C" int r4d_rad_mqa_attn_sparse_h256(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r4d_opt(a, 0);
    const RadTensor* kv    = r4d_opt(a, 1);
    const RadTensor* slots = r4d_opt(a, 2);
    const RadTensor* len   = r4d_opt(a, 3);
    const RadTensor* out   = r4d_opt(a, 4);
    if (!q || !kv || !slots || !len || !out) return R4D_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M     = std::min<long>(M_t, (long)r4d_geti_or(a, "M", M_t));
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long D     = (long)r4d_geti_or(a, "head_dim", 0);
    const long bs    = (long)r4d_geti_or(a, "block_size", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const char* kvd  = r4d_gets(a, "kv_dtype");
    const char* dt   = r4d_gets(a, "dtype");

    bool fp8 = false;
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) fp8 = true;
        else if (std::strcmp(kvd, "bf16")) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    if (dt && *dt && std::strcmp(dt, "bf16")) return R4D_NO(RAD_E_UNSUPPORTED);
    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16 || kv->dtype != (fp8 ? RAD_U8 : RAD_BF16) ||
        slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (M < 1 || M > 65535 || heads < 1 || heads > 64 || D != kD || bs < 1) return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!head_mat(q, M, heads, &q_r, &q_h) || !head_mat(out, M, heads, &o_r, &o_h))
        return R4D_NO(RAD_E_SHAPE);
    const long row = fp8 ? 2 * kD + 4 * (2 * kD / 128) : 2 * kD;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2] || (long)kv->shape[0] * bs > INT_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->shape[1] > INT_MAX || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    /* Key rows are read 16 bytes (bf16) or 8 bytes and a scale dword (fp8) at a time. */
    const long eb = fp8 ? 1 : 2, al = fp8 ? 8 : 16;
    if (((uintptr_t)kv->data % al) || (kv->stride[0] * eb) % al || (kv->stride[2] * eb) % al)
        return R4D_NO(RAD_E_UNSUPPORTED);

    Meta m{};
    m.q = (const uint16_t*)q->data;
    m.kv = (const uint8_t*)kv->data;
    m.slots = (const int32_t*)slots->data;
    m.len = (const int32_t*)len->data;
    m.out = (uint16_t*)out->data;
    m.q_r = q_r; m.q_h = q_h; m.o_r = o_r; m.o_h = o_h;
    m.kv_p = (long)kv->stride[0] * eb;           /* bytes */
    m.kv_t = (long)kv->stride[2] * eb;
    m.sl_r = (long)slots->stride[0]; m.sl_c = (long)slots->stride[1];
    m.ln_s = (long)len->stride[0];
    m.rows = (int)M;
    m.heads = (int)heads;
    m.bs = (int)bs;
    m.max_sel = (int)slots->shape[1];
    m.max_slots = (int)((long)kv->shape[0] * bs);
    m.sscale = scale * 1.4426950408889634f;
    m.chunk = m.max_sel;
    m.splits = 1;
    if (M <= kSplitRowsWide) {
        const int chunk = split_chunk(m.max_sel) * (M > kSplitRows ? kWideFactor : 1);
        const int splits = (m.max_sel + chunk - 1) / chunk;
        const int64_t need = (int64_t)M * heads * splits * kPart * 4;
        if (splits > 1 && a->scratch && a->scratch_bytes >= need) {
            m.chunk = chunk;
            m.splits = splits;
            m.part = (float*)a->scratch;
        }
    }
    const dim3 grid((unsigned)M, (unsigned)m.splits, (unsigned)((heads + 15) / 16));
    const int rc = fp8 ? R4D_EMIT(s, mqa_sparse_h256_kernel<true>, grid, dim3(kThreads), 0, m)
                       : R4D_EMIT(s, mqa_sparse_h256_kernel<false>, grid, dim3(kThreads), 0, m);
    if (rc != RAD_OK || !m.part) return rc;
    return R4D_EMIT(s, mqa_sparse_h256_merge, dim3((unsigned)M, (unsigned)heads), dim3(kD), 0, m);
}
