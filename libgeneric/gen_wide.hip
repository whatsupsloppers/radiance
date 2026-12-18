// gen_wide.hip -- WideResidualConnection's three elementwise ops and clamped squared ReLU.
//
//   wide_read   x[r, i] = sum_s round_dt(sigmoid(logit[s])) * h[r, s, i]
//   wide_write  h[r, s, i] = ret[s] * h[r, s, i] + wr[s] * update[r, i]
//                  ret[s] = 1 - max_forget * sigmoid(-retention_logit[s])
//                  wr[s]  = 2 * sigmoid(write_logit[s])
//   clamped_relu2 y = relu(scale * tanh(x / scale))^2  (scale <= 0: plain relu(x)^2)
//
// The oracle is libref/ref_elementwise.cpp. All arithmetic is f32; the wide factors are rounded
// once to h's dtype (a bf16/f16 factor multiplies in f32) and every output is rounded once on
// store. Layouts mirror ref's wide_off/rowoff: h is [rows, hc, n] (or rank-2 [rows, hc*n], or
// flat), x/y/update are row-major at their own pitches, and the logit vectors are read at the
// tensor's last stride. The hc gates are computed once per block.
//
// Two forms per op. The bf16 fast path (every operand bf16 -- the logits any float dtype --, unit
// column strides, rows at one uniform pitch, n and every row/stream pitch a multiple of 8, 16-byte
// aligned bases: the model's 3072/4096/12288-wide rows always qualify) gives each thread eight
// consecutive columns of one row through 16-byte loads and stores, over a flat grid-stride loop on
// (row, column group). Anything else takes the generic form, one thread an (r, i) element through
// the runtime-dtype loads. Both do the same f32 operations in the same order with the same
// rounding points, so their outputs are bit-identical.
#include "gen_common.h"
#include "gen_plugin.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__device__ __forceinline__ float gw_ld(uint32_t dt, const void* p, long i) {
    if (dt == RAD_F32) return ((const float*)p)[i];
    if (dt == RAD_F16) return (float)((const _Float16*)p)[i];
    return bf16_to_f32(((const uint16_t*)p)[i]);
}

__device__ __forceinline__ void gw_st(uint32_t dt, void* p, long i, float v) {
    if (dt == RAD_F32) ((float*)p)[i] = v;
    else if (dt == RAD_F16) ((_Float16*)p)[i] = (_Float16)v;
    else ((uint16_t*)p)[i] = f32_to_bf16(v);
}

__device__ __forceinline__ float gw_round(uint32_t dt, float v) {
    if (dt == RAD_F32) return v;
    if (dt == RAD_F16) return (float)((_Float16)v);
    return bf16_to_f32(f32_to_bf16(v));
}

/* act_sigmoid: 1 / (1 + ref_exp(-x)); ref_exp computes exp in double and rounds once to f32. */
__device__ __forceinline__ float gw_sigmoid(float x) {
    const float e = (float)exp(-(double)x);
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
}

/* h's [rows, hc, n] layout, unified across rank >= 3, rank 2 [rows, hc*n] and flat. */
struct GWideLayout {
    long rstride, sstride, istride;
};

/* A row-major [rows, cols] view at its own row pitch and column stride, mirroring rowoff(). */
struct GWRowLayout {
    int  outer;
    long shape[8];
    long stride[8];
    long pitch;
    long col;
};

__device__ __forceinline__ long gw_rowoff(const GWRowLayout& L, long r) {
    if (L.outer > 0) {
        long off = 0;
        for (int i = 0; i < L.outer; ++i) {
            const long s = L.shape[i];
            if (s <= 0) return 0;
            off += (r % s) * L.stride[i];
            r /= s;
        }
        return off;
    }
    return r * L.pitch;
}

struct GWReadMeta {
    GWideLayout h;
    GWRowLayout x;
    long rows, n, hc, wstride;
    uint32_t hdt, wdt, xdt;
};

struct GWWriteMeta {
    GWideLayout h;
    GWRowLayout u;
    long rows, n, hc, wlstride, rlstride;
    float max_forget;
    uint32_t hdt, udt, wldt, rldt;
};

struct GWClampMeta {
    GWRowLayout x, y;
    long rows, n;
    float scale;
    uint32_t xdt, ydt;
};

/* ------------------------------------------------------------------ wide_read */

__global__ __launch_bounds__(256) void gw_wide_read_kernel(
    const void* __restrict__ h, const void* __restrict__ wl, void* __restrict__ x,
    GWReadMeta m) {
    __shared__ float factor[64];
    for (long s = threadIdx.x; s < m.hc; s += blockDim.x) {
        const float sig = gw_sigmoid(gw_ld(m.wdt, wl, s * m.wstride));
        factor[s] = gw_round(m.hdt, sig);
    }
    gen_lds_barrier();

    const long total = m.rows * m.n;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long r = idx / m.n, i = idx - r * m.n;
        const long hbase = r * m.h.rstride + i * m.h.istride;
        float acc = 0.0f;
        for (long s = 0; s < m.hc; ++s) {
            const float hv = gw_ld(m.hdt, h, hbase + s * m.h.sstride);
            acc = __fadd_rn(acc, __fmul_rn(factor[s], hv));
        }
        gw_st(m.xdt, x, gw_rowoff(m.x, r) + i * m.x.col, acc);
    }
}

/* ------------------------------------------------------------------ wide_write */

__global__ __launch_bounds__(256) void gw_wide_write_kernel(
    void* __restrict__ h, const void* __restrict__ u, const void* __restrict__ wl,
    const void* __restrict__ rl, GWWriteMeta m) {
    __shared__ float swr[64], sret[64];
    for (long s = threadIdx.x; s < m.hc; s += blockDim.x) {
        const float wlv = gw_ld(m.wldt, wl, s * m.wlstride);
        const float rlv = gw_ld(m.rldt, rl, s * m.rlstride);
        swr[s] = __fmul_rn(2.0f, gw_sigmoid(wlv));
        sret[s] = __fadd_rn(1.0f, -__fmul_rn(m.max_forget, gw_sigmoid(-rlv)));
    }
    gen_lds_barrier();

    const long total = m.rows * m.n;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long r = idx / m.n, i = idx - r * m.n;
        const float upd = gw_ld(m.udt, u, gw_rowoff(m.u, r) + i * m.u.col);
        const long hbase = r * m.h.rstride + i * m.h.istride;
        for (long s = 0; s < m.hc; ++s) {
            const long off = hbase + s * m.h.sstride;
            const float old = gw_ld(m.hdt, h, off);
            const float nw = __fadd_rn(__fmul_rn(sret[s], old), __fmul_rn(swr[s], upd));
            gw_st(m.hdt, h, off, nw);
        }
    }
}

/* ------------------------------------------------------------------ clamped_relu2 */

__global__ __launch_bounds__(256) void gw_clamped_relu2_kernel(
    const void* __restrict__ x, void* __restrict__ y, GWClampMeta m) {
    const long total = m.rows * m.n;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long r = idx / m.n, i = idx - r * m.n;
        float v = gw_ld(m.xdt, x, gw_rowoff(m.x, r) + i * m.x.col);
        if (m.scale > 0.0f) v = __fmul_rn(m.scale, tanhf(__fdiv_rn(v, m.scale)));
        const float t = v > 0.0f ? v : 0.0f;
        gw_st(m.ydt, y, gw_rowoff(m.y, r) + i * m.y.col, __fmul_rn(t, t));
    }
}

/* ------------------------------------------------------------------ bf16 x8 fast paths
 * The vector form follows the design of PR #1394's libr4d/r4d_nemochonk_elem_bf16.hip (hazyumps):
 * 256 threads, each thread eight consecutive bf16 columns of one row through one 16-byte access
 * per operand row, a flat grid-stride loop over (row, column group), bf16 types at compile time.
 * The arithmetic is this file's generic kernels', operation for operation (__fmul_rn/__fadd_rn,
 * the same gates, tanhf, f32_to_bf16 on store), so a fast-path output is bit-identical to the
 * generic one. The flat index is 32-bit when the launcher has checked it fits (I32). */

constexpr int GW_VEC = 8;   /* bf16 columns a thread: one 16-byte access */

struct GWVecRead {
    long hr, hs, xr;        /* h row and stream pitch, x row pitch, in elements */
    long rows, groups;      /* groups = n / 8 */
    long wstride;
    int  hc;
    uint32_t wdt;
};

struct GWVecWrite {
    long hr, hs, ur;
    long rows, groups;
    long wlstride, rlstride;
    float max_forget;
    int  hc;
    uint32_t wldt, rldt;
};

struct GWVecClamp {
    long xr, yr;
    long rows, groups;
    float scale, inv;       /* inv = 1 / scale when exact (a power of two), else 0 */
};

__device__ __forceinline__ void gw_unpack8(const uint4 w, float* f) {
    f[0] = bf16w_lo(w.x); f[1] = bf16w_hi(w.x);
    f[2] = bf16w_lo(w.y); f[3] = bf16w_hi(w.y);
    f[4] = bf16w_lo(w.z); f[5] = bf16w_hi(w.z);
    f[6] = bf16w_lo(w.w); f[7] = bf16w_hi(w.w);
}

/* f32_to_bf16 on each value (nearest even, NaN kept NaN), packed low column first. */
__device__ __forceinline__ uint4 gw_pack8(const float* f) {
    uint4 o;
    o.x = (uint32_t)f32_to_bf16(f[0]) | ((uint32_t)f32_to_bf16(f[1]) << 16);
    o.y = (uint32_t)f32_to_bf16(f[2]) | ((uint32_t)f32_to_bf16(f[3]) << 16);
    o.z = (uint32_t)f32_to_bf16(f[4]) | ((uint32_t)f32_to_bf16(f[5]) << 16);
    o.w = (uint32_t)f32_to_bf16(f[6]) | ((uint32_t)f32_to_bf16(f[7]) << 16);
    return o;
}

/* The flat (row, group) walk: one division a thread for the start and one for the stride, then a
 * carry per step. */
template <typename I>
struct GWWalk {
    I r, c, dr, dc, groups;
    __device__ __forceinline__ GWWalk(I idx, I stride, I g) : groups(g) {
        r = idx / g;
        c = idx - r * g;
        dr = stride / g;
        dc = stride - dr * g;
    }
    __device__ __forceinline__ void next() {
        r += dr;
        c += dc;
        if (c >= groups) { c -= groups; ++r; }
    }
};

/* wide_read: x[r, c..c+8) = sum_s factor[s] * h[r, s, c..c+8), the hc stream loads issued
 * together. HC > 0 is the stream count at compile time (the model's 3); 0 reads m.hc. */
template <int HC, typename I>
__global__ __launch_bounds__(256) void gw_wide_read_bf16x8_kernel(
    const uint16_t* __restrict__ h, const void* __restrict__ wl, uint16_t* __restrict__ x,
    GWVecRead m) {
    __shared__ float factor[64];
    const int hc = HC > 0 ? HC : m.hc;
    for (int s = threadIdx.x; s < hc; s += blockDim.x) {
        const float sig = gw_sigmoid(gw_ld(m.wdt, wl, s * m.wstride));
        factor[s] = gw_round(RAD_BF16, sig);
    }
    gen_lds_barrier();

    const I total = (I)(m.rows * m.groups);
    const I stride = (I)gridDim.x * (I)blockDim.x;
    I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x;
    if (idx >= total) return;
    GWWalk<I> it(idx, stride, (I)m.groups);
    for (; idx < total; idx += stride, it.next()) {
        const long col = (long)it.c * GW_VEC;
        const uint16_t* hp = h + (long)it.r * m.hr + col;
        float acc[GW_VEC];
#pragma unroll
        for (int e = 0; e < GW_VEC; ++e) acc[e] = 0.0f;
        if constexpr (HC > 0) {
            uint4 w[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) w[s] = *(const uint4*)(hp + s * m.hs);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float hv[GW_VEC];
                gw_unpack8(w[s], hv);
                const float f = factor[s];
#pragma unroll
                for (int e = 0; e < GW_VEC; ++e) acc[e] = __fadd_rn(acc[e], __fmul_rn(f, hv[e]));
            }
        } else {
            for (int s = 0; s < hc; ++s) {
                float hv[GW_VEC];
                gw_unpack8(*(const uint4*)(hp + s * m.hs), hv);
                const float f = factor[s];
#pragma unroll
                for (int e = 0; e < GW_VEC; ++e) acc[e] = __fadd_rn(acc[e], __fmul_rn(f, hv[e]));
            }
        }
        *(uint4*)(x + (long)it.r * m.xr + col) = gw_pack8(acc);
    }
}

/* wide_write, in place: h[r, s, c..c+8) = ret[s] * h + wr[s] * update[r, c..c+8). */
template <int HC, typename I>
__global__ __launch_bounds__(256) void gw_wide_write_bf16x8_kernel(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ u, const void* __restrict__ wl,
    const void* __restrict__ rl, GWVecWrite m) {
    __shared__ float swr[64], sret[64];
    const int hc = HC > 0 ? HC : m.hc;
    for (int s = threadIdx.x; s < hc; s += blockDim.x) {
        const float wlv = gw_ld(m.wldt, wl, s * m.wlstride);
        const float rlv = gw_ld(m.rldt, rl, s * m.rlstride);
        swr[s] = __fmul_rn(2.0f, gw_sigmoid(wlv));
        sret[s] = __fadd_rn(1.0f, -__fmul_rn(m.max_forget, gw_sigmoid(-rlv)));
    }
    gen_lds_barrier();

    const I total = (I)(m.rows * m.groups);
    const I stride = (I)gridDim.x * (I)blockDim.x;
    I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x;
    if (idx >= total) return;
    GWWalk<I> it(idx, stride, (I)m.groups);
    for (; idx < total; idx += stride, it.next()) {
        const long col = (long)it.c * GW_VEC;
        uint16_t* hp = h + (long)it.r * m.hr + col;
        float upd[GW_VEC];
        gw_unpack8(*(const uint4*)(u + (long)it.r * m.ur + col), upd);
        if constexpr (HC > 0) {
            uint4 w[HC];
#pragma unroll
            for (int s = 0; s < HC; ++s) w[s] = *(const uint4*)(hp + s * m.hs);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                float hv[GW_VEC];
                gw_unpack8(w[s], hv);
                const float rt = sret[s], wr = swr[s];
#pragma unroll
                for (int e = 0; e < GW_VEC; ++e)
                    hv[e] = __fadd_rn(__fmul_rn(rt, hv[e]), __fmul_rn(wr, upd[e]));
                *(uint4*)(hp + s * m.hs) = gw_pack8(hv);
            }
        } else {
            for (int s = 0; s < hc; ++s) {
                float hv[GW_VEC];
                gw_unpack8(*(const uint4*)(hp + s * m.hs), hv);
                const float rt = sret[s], wr = swr[s];
#pragma unroll
                for (int e = 0; e < GW_VEC; ++e)
                    hv[e] = __fadd_rn(__fmul_rn(rt, hv[e]), __fmul_rn(wr, upd[e]));
                *(uint4*)(hp + s * m.hs) = gw_pack8(hv);
            }
        }
    }
}

/* clamped_relu2 on eight columns. With INV the division x / scale is x * (1 / scale), exact
 * because the launcher passes INV only for a power-of-two scale whose inverse is a normal float:
 * both are the correctly rounded value of the same real quotient, so the bits match. */
template <bool INV, typename I>
__global__ __launch_bounds__(256) void gw_clamped_relu2_bf16x8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, GWVecClamp m) {
    const I total = (I)(m.rows * m.groups);
    const I stride = (I)gridDim.x * (I)blockDim.x;
    I idx = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x;
    if (idx >= total) return;
    GWWalk<I> it(idx, stride, (I)m.groups);
    for (; idx < total; idx += stride, it.next()) {
        const long col = (long)it.c * GW_VEC;
        float v[GW_VEC];
        gw_unpack8(*(const uint4*)(x + (long)it.r * m.xr + col), v);
#pragma unroll
        for (int e = 0; e < GW_VEC; ++e) {
            float a = v[e];
            if (m.scale > 0.0f)
                a = __fmul_rn(m.scale, tanhf(INV ? __fmul_rn(a, m.inv) : __fdiv_rn(a, m.scale)));
            const float t = a > 0.0f ? a : 0.0f;
            v[e] = __fmul_rn(t, t);
        }
        *(uint4*)(y + (long)it.r * m.yr + col) = gw_pack8(v);
    }
}

/* ------------------------------------------------------------------ host helpers */

static bool gw_float_dt(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16;
}

static int gw_h_layout(const RadTensor* t, long n, long hc, GWideLayout* L) {
    if (!t || !t->data || t->rank < 1 || t->rank > 8) return RAD_E_SHAPE;
    if (t->rank >= 3) {
        const uint32_t k = t->rank;
        L->rstride = t->stride[k - 3];
        L->sstride = t->stride[k - 2];
        L->istride = t->stride[k - 1];
    } else if (t->rank == 2) {
        L->rstride = t->stride[0];
        L->sstride = n * t->stride[1];
        L->istride = t->stride[1];
    } else {
        L->rstride = hc * n;
        L->sstride = n;
        L->istride = 1;
    }
    return RAD_OK;
}

static int gw_row_layout(const RadTensor* t, long cols, GWRowLayout* L) {
    std::memset(L, 0, sizeof *L);
    if (!t || !t->data || t->rank < 1 || t->rank > 8 || cols <= 0) return RAD_E_SHAPE;
    L->col = t->stride[t->rank - 1];
    if (t->rank >= 2 && t->shape[t->rank - 1] == cols) {
        L->outer = (int)t->rank - 1;
        for (int j = 0; j < L->outer; ++j) {
            const int d = (int)t->rank - 2 - j;
            L->shape[j] = t->shape[d];
            L->stride[j] = t->stride[d];
        }
    } else {
        L->outer = 0;
        L->pitch = cols;
    }
    return RAD_OK;
}

static long gw_wvec_stride(const RadTensor* t) {
    return (t && t->rank >= 2) ? t->stride[t->rank - 1] : 1;
}

static unsigned gw_grid(long total) {
    const long blocks = (total + 255) / 256;
    return (unsigned)(blocks > 65535 ? 65535 : (blocks < 1 ? 1 : blocks));
}

/* The one row pitch a GWRowLayout reduces to for rows [0, rows), if it does: unit column stride
 * and every non-unit outer axis dense over the ones inside it, so gw_rowoff(L, r) == r * pitch. */
static bool gw_flat_pitch(const GWRowLayout& L, long* pitch) {
    if (L.col != 1) return false;
    if (L.outer == 0) {
        *pitch = L.pitch;
        return true;
    }
    long p = 0, span = 0;
    for (int j = 0; j < L.outer; ++j) {
        if (L.shape[j] == 1) continue;
        if (L.shape[j] <= 0) return false;
        if (span == 0) {
            p = L.stride[j];
            span = L.shape[j];
        } else {
            if (L.stride[j] != p * span) return false;
            span *= L.shape[j];
        }
    }
    *pitch = p;
    return true;
}

static bool gw_al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

/* Whether the flat index of `total` work items, plus one grid stride, fits 32 bits. */
static bool gw_i32(long total, unsigned grid) {
    return total + (long)grid * 256 < 0xffffffffL;
}

/* The power-of-two scale's exact inverse, 0 when scale is not one (or the inverse is not a normal
 * float). */
static float gw_exact_inv(float scale) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) return 0.0f;
    int ex = 0;
    if (std::frexp(scale, &ex) != 0.5f) return 0.0f;
    if (ex <= -125 || ex >= 126) return 0.0f;
    return std::ldexp(1.0f, 1 - ex);
}

}  // namespace

extern "C" int gen_rad_wide_read(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return GEN_NO(RAD_E_INVAL);
    const RadTensor* H = gen_opt(a, 0);
    const RadTensor* W = gen_opt(a, 1);
    const RadTensor* X = gen_opt(a, 2);
    if (!H || !W || !X) return GEN_NO(RAD_E_INVAL);
    const long n = (long)gen_geti_or(a, "n", 0), hc = (long)gen_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 1 || hc > 64 || gen_numel(W) < hc) return GEN_NO(RAD_E_SHAPE);
    if (!gw_float_dt(H->dtype) || !gw_float_dt(W->dtype) || !gw_float_dt(X->dtype))
        return GEN_NO(RAD_E_DTYPE);
    const long rows = gen_numel(X) / n;
    if (rows <= 0 || gen_numel(H) < rows * hc * n) return GEN_NO(RAD_E_SHAPE);

    GWReadMeta m{};
    int rc = gw_h_layout(H, n, hc, &m.h);
    if (rc != RAD_OK) return GEN_NO(rc);
    rc = gw_row_layout(X, n, &m.x);
    if (rc != RAD_OK) return GEN_NO(rc);
    m.rows = rows;
    m.n = n;
    m.hc = hc;
    m.wstride = gw_wvec_stride(W);
    m.hdt = H->dtype;
    m.wdt = W->dtype;
    m.xdt = X->dtype;

    long xr = 0;
    if (H->dtype == RAD_BF16 && X->dtype == RAD_BF16 && n % GW_VEC == 0 && m.h.istride == 1 &&
        m.h.rstride % GW_VEC == 0 && m.h.sstride % GW_VEC == 0 && gw_flat_pitch(m.x, &xr) &&
        xr % GW_VEC == 0 && gw_al16(gen_p(H)) && gw_al16(gen_p(X))) {
        GWVecRead v{};
        v.hr = m.h.rstride;
        v.hs = m.h.sstride;
        v.xr = xr;
        v.rows = rows;
        v.groups = n / GW_VEC;
        v.wstride = m.wstride;
        v.hc = (int)hc;
        v.wdt = W->dtype;
        const long total = rows * v.groups;
        const unsigned grid = gw_grid(total);
        const uint16_t* hp = (const uint16_t*)gen_p(H);
        const void* wp = gen_p(W);
        uint16_t* xp = (uint16_t*)gen_wp(X);
        if (gw_i32(total, grid)) {
            if (hc == 3)
                return GEN_EMIT(s, (gw_wide_read_bf16x8_kernel<3, uint32_t>), dim3(grid),
                                dim3(256), 0, hp, wp, xp, v);
            return GEN_EMIT(s, (gw_wide_read_bf16x8_kernel<0, uint32_t>), dim3(grid), dim3(256),
                            0, hp, wp, xp, v);
        }
        return GEN_EMIT(s, (gw_wide_read_bf16x8_kernel<0, long>), dim3(grid), dim3(256), 0, hp,
                        wp, xp, v);
    }
    return GEN_EMIT(s, gw_wide_read_kernel, dim3(gw_grid(rows * n)), dim3(256), 0,
                    (const void*)gen_p(H), (const void*)gen_p(W), gen_wp(X), m);
}

extern "C" int gen_rad_wide_write(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return GEN_NO(RAD_E_INVAL);
    const RadTensor* H = gen_opt(a, 0);
    const RadTensor* U = gen_opt(a, 1);
    const RadTensor* WL = gen_opt(a, 2);
    const RadTensor* RL = gen_opt(a, 3);
    if (!H || !U || !WL || !RL) return GEN_NO(RAD_E_INVAL);
    const long n = (long)gen_geti_or(a, "n", 0), hc = (long)gen_geti_or(a, "hc", 0);
    const float max_forget = (float)gen_getf(a, "max_forget", 0.0);
    if (n <= 0 || hc < 1 || hc > 64 || gen_numel(WL) < hc || gen_numel(RL) < hc ||
        !(max_forget >= 0.0f) || !std::isfinite(max_forget))
        return GEN_NO(RAD_E_SHAPE);
    if (!gw_float_dt(H->dtype) || !gw_float_dt(U->dtype) || !gw_float_dt(WL->dtype) ||
        !gw_float_dt(RL->dtype))
        return GEN_NO(RAD_E_DTYPE);
    const long rows = gen_numel(U) / n;
    if (rows <= 0 || gen_numel(U) < rows * n || gen_numel(H) < rows * hc * n)
        return GEN_NO(RAD_E_SHAPE);

    GWWriteMeta m{};
    int rc = gw_h_layout(H, n, hc, &m.h);
    if (rc != RAD_OK) return GEN_NO(rc);
    rc = gw_row_layout(U, n, &m.u);
    if (rc != RAD_OK) return GEN_NO(rc);
    m.rows = rows;
    m.n = n;
    m.hc = hc;
    m.wlstride = gw_wvec_stride(WL);
    m.rlstride = gw_wvec_stride(RL);
    m.max_forget = max_forget;
    m.hdt = H->dtype;
    m.udt = U->dtype;
    m.wldt = WL->dtype;
    m.rldt = RL->dtype;

    long ur = 0;
    if (H->dtype == RAD_BF16 && U->dtype == RAD_BF16 && n % GW_VEC == 0 && m.h.istride == 1 &&
        m.h.rstride % GW_VEC == 0 && m.h.sstride % GW_VEC == 0 && gw_flat_pitch(m.u, &ur) &&
        ur % GW_VEC == 0 && gw_al16(gen_p(H)) && gw_al16(gen_p(U))) {
        GWVecWrite v{};
        v.hr = m.h.rstride;
        v.hs = m.h.sstride;
        v.ur = ur;
        v.rows = rows;
        v.groups = n / GW_VEC;
        v.wlstride = m.wlstride;
        v.rlstride = m.rlstride;
        v.max_forget = max_forget;
        v.hc = (int)hc;
        v.wldt = WL->dtype;
        v.rldt = RL->dtype;
        const long total = rows * v.groups;
        const unsigned grid = gw_grid(total);
        uint16_t* hp = (uint16_t*)gen_wp(H);
        const uint16_t* up = (const uint16_t*)gen_p(U);
        const void* wlp = gen_p(WL);
        const void* rlp = gen_p(RL);
        if (gw_i32(total, grid)) {
            if (hc == 3)
                return GEN_EMIT(s, (gw_wide_write_bf16x8_kernel<3, uint32_t>), dim3(grid),
                                dim3(256), 0, hp, up, wlp, rlp, v);
            return GEN_EMIT(s, (gw_wide_write_bf16x8_kernel<0, uint32_t>), dim3(grid), dim3(256),
                            0, hp, up, wlp, rlp, v);
        }
        return GEN_EMIT(s, (gw_wide_write_bf16x8_kernel<0, long>), dim3(grid), dim3(256), 0, hp,
                        up, wlp, rlp, v);
    }
    return GEN_EMIT(s, gw_wide_write_kernel, dim3(gw_grid(rows * n)), dim3(256), 0,
                    gen_wp(H), (const void*)gen_p(U), (const void*)gen_p(WL),
                    (const void*)gen_p(RL), m);
}

extern "C" int gen_rad_clamped_relu2(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return GEN_NO(RAD_E_INVAL);
    const RadTensor* X = gen_opt(a, 0);
    const RadTensor* Y = gen_opt(a, 1);
    if (!X || !Y) return GEN_NO(RAD_E_INVAL);
    const long n = (long)gen_geti_or(a, "n", 0);
    const float scale = (float)gen_getf(a, "scale", 0.0);
    if (n <= 0) return GEN_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale)) return GEN_NO(RAD_E_INVAL);   /* scale <= 0: plain relu(x)^2 */
    if (!gw_float_dt(X->dtype) || !gw_float_dt(Y->dtype)) return GEN_NO(RAD_E_DTYPE);
    const long rows = gen_numel(Y) / n;
    if (rows <= 0 || gen_numel(X) < rows * n) return GEN_NO(RAD_E_SHAPE);

    GWClampMeta m{};
    int rc = gw_row_layout(X, n, &m.x);
    if (rc != RAD_OK) return GEN_NO(rc);
    rc = gw_row_layout(Y, n, &m.y);
    if (rc != RAD_OK) return GEN_NO(rc);
    m.rows = rows;
    m.n = n;
    m.scale = scale;
    m.xdt = X->dtype;
    m.ydt = Y->dtype;

    long xr = 0, yr = 0;
    if (X->dtype == RAD_BF16 && Y->dtype == RAD_BF16 && n % GW_VEC == 0 &&
        gw_flat_pitch(m.x, &xr) && gw_flat_pitch(m.y, &yr) && xr % GW_VEC == 0 &&
        yr % GW_VEC == 0 && gw_al16(gen_p(X)) && gw_al16(gen_p(Y))) {
        GWVecClamp v{};
        v.xr = xr;
        v.yr = yr;
        v.rows = rows;
        v.groups = n / GW_VEC;
        v.scale = scale;
        v.inv = gw_exact_inv(scale);
        const long total = rows * v.groups;
        const unsigned grid = gw_grid(total);
        const uint16_t* xp = (const uint16_t*)gen_p(X);
        uint16_t* yp = (uint16_t*)gen_wp(Y);
        if (gw_i32(total, grid)) {
            if (v.inv != 0.0f)
                return GEN_EMIT(s, (gw_clamped_relu2_bf16x8_kernel<true, uint32_t>), dim3(grid),
                                dim3(256), 0, xp, yp, v);
            return GEN_EMIT(s, (gw_clamped_relu2_bf16x8_kernel<false, uint32_t>), dim3(grid),
                            dim3(256), 0, xp, yp, v);
        }
        if (v.inv != 0.0f)
            return GEN_EMIT(s, (gw_clamped_relu2_bf16x8_kernel<true, long>), dim3(grid), dim3(256),
                            0, xp, yp, v);
        return GEN_EMIT(s, (gw_clamped_relu2_bf16x8_kernel<false, long>), dim3(grid), dim3(256),
                        0, xp, yp, v);
    }
    return GEN_EMIT(s, gw_clamped_relu2_kernel, dim3(gw_grid(rows * n)), dim3(256), 0,
                    (const void*)gen_p(X), gen_wp(Y), m);
}
