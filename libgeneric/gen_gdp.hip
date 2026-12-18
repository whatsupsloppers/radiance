// gen_gdp.hip -- Gated DeltaProduct (GDP): expanded-row prefill, decode recurrence and gated norm.
//
// Straightforward hardware-neutral HIP kernels mirroring libref/ref_gdn.cpp's gdp ops. The
// layouts are:
//
//   x          [M, conv_dim], channels [q (H*K) | k (H*U*K) | v (H*U*V)]
//   q, k       [U*M, H*K] or [U*M, H, K]        v [U*M, H*V] or [U*M, H, V]
//   g, beta    [U*M, H] f32
//   state      [n_slots, H, V, K] f32           o [M, H*V] or [M, H, V]
//
// Arbitrary row/column pitches are honoured for x, a, b, state, state_idx and the outputs; no
// 16-byte alignment is assumed. Arithmetic is f32, matching libref's rounding points.
#include "gen_common.h"
#include "gen_plugin.h"
#include "rad_gdp_anchor.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>

namespace {

__device__ __forceinline__ float gdp_softplus(float x, float thr) {
    if (x > thr) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

__device__ __forceinline__ float gdp_ld(uint32_t dt, const void* p, long i) {
    if (dt == RAD_F32) return ((const float*)p)[i];
    if (dt == RAD_F16) return (float)((const _Float16*)p)[i];
    return bf16_to_f32(((const uint16_t*)p)[i]);
}

__device__ __forceinline__ void gdp_st(uint32_t dt, void* p, long i, float v) {
    if (dt == RAD_F32) ((float*)p)[i] = v;
    else if (dt == RAD_F16) ((_Float16*)p)[i] = (_Float16)v;
    else ((uint16_t*)p)[i] = f32_to_bf16(v);
}

/* ------------------------------------------------------------------ cu_mul */

__device__ __forceinline__ long gdp_i32_off(long j, int mode, long cols, long s0, long s1) {
    if (mode == 0) return j;
    if (mode == 1) return j * s0;
    const long r = cols > 0 ? j / cols : 0;
    const long c = cols > 0 ? j % cols : j;
    return r * s0 + c * s1;
}

__global__ __launch_bounds__(256) void gdp_cu_mul_kernel(
    const int* __restrict__ len, int* __restrict__ out, long n, int mult,
    int lmode, long lcols, long ls0, long ls1,
    int omode, long ocols, long os0, long os1) {
    const long j = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int base = len[gdp_i32_off(0, lmode, lcols, ls0, ls1)];
    const int v = len[gdp_i32_off(j, lmode, lcols, ls0, ls1)];
    const long long r = (long long)mult * ((long long)v - (long long)base);
    out[gdp_i32_off(j, omode, ocols, os0, os1)] = (int)r;
}

/* ------------------------------------------------------------------ gdp_prep */

struct GdpPrepMeta {
    long x_row, x_col, a_row, a_col, b_row, b_col;
    long cu_stride, alog_stride, dtb_stride;
    long q_row, q_head, q_dim, k_row, k_head, k_dim, v_row, v_head, v_dim;
    long g_row, g_head, beta_row, beta_head;
    int H, K, V, U, chunk, M, N;
    uint32_t xdt, adt, bdt, qdt, kdt, vdt, gdt, betadt;
    float l2_eps, sp_thr, lower;
    int has_lower;
};

__global__ __launch_bounds__(256) void gdp_prep_tokens_kernel(
    const void* __restrict__ x, const void* __restrict__ av, const void* __restrict__ bv,
    const void* __restrict__ alog, const void* __restrict__ dtb,
    const int* __restrict__ cu, void* __restrict__ q, void* __restrict__ k,
    void* __restrict__ v, float* __restrict__ g, float* __restrict__ beta,
    GdpPrepMeta m) {
    const long th = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long total = (long)m.M * m.H;
    if (th >= total) return;
    const long t = th / m.H, h = th % m.H;
    const float al = ((const float*)alog)[(long)h * m.alog_stride];
    const float dt = ((const float*)dtb)[(long)h * m.dtb_stride];
    const float aval = gdp_ld(m.adt, av, t * m.a_row + h * m.a_col);
    float g0 = -expf(al) * gdp_softplus(aval + dt, m.sp_thr);
    if (m.has_lower && g0 < m.lower) g0 = m.lower;

    const long qdim = (long)m.H * m.K;
    const long kdim = (long)m.H * m.U * m.K;
    const long xbase = t * m.x_row;

    float sq = 0.0f;
    for (int d = 0; d < m.K; ++d) {
        const float val = gdp_ld(m.xdt, x, xbase + (long)(h * m.K + d) * m.x_col);
        sq += val * val;
    }
    const float qs = 1.0f / sqrtf(sq + m.l2_eps);

    for (int j = 0; j < m.U; ++j) {
        const long e = (long)m.U * t + j;
        g[e * m.g_row + h * m.g_head] = (j == 0) ? g0 : 0.0f;
        const float bval = gdp_ld(m.bdt, bv, t * m.b_row + (long)(h * m.U + j) * m.b_col);
        beta[e * m.beta_row + h * m.beta_head] = 1.0f / (1.0f + expf(-bval));

        const long kc = qdim + (long)(h * m.U + j) * m.K;
        float sk = 0.0f;
        for (int d = 0; d < m.K; ++d) {
            const float val = gdp_ld(m.xdt, x, xbase + (kc + d) * m.x_col);
            sk += val * val;
        }
        const float ks = 1.0f / sqrtf(sk + m.l2_eps);
        for (int d = 0; d < m.K; ++d) {
            const float val = gdp_ld(m.xdt, x, xbase + (kc + d) * m.x_col);
            gdp_st(m.kdt, k, e * m.k_row + h * m.k_head + (long)d * m.k_dim, val * ks);
        }
        const long vc = qdim + kdim + (long)(h * m.U + j) * m.V;
        for (int d = 0; d < m.V; ++d) {
            const float val = gdp_ld(m.xdt, x, xbase + (vc + d) * m.x_col);
            gdp_st(m.vdt, v, e * m.v_row + h * m.v_head + (long)d * m.v_dim, val);
        }
        if (j == m.U - 1) {
            for (int d = 0; d < m.K; ++d) {
                const float val = gdp_ld(m.xdt, x, xbase + (long)(h * m.K + d) * m.x_col);
                gdp_st(m.qdt, q, e * m.q_row + h * m.q_head + (long)d * m.q_dim, val * qs);
            }
        } else {
            for (int d = 0; d < m.K; ++d)
                gdp_st(m.qdt, q, e * m.q_row + h * m.q_head + (long)d * m.q_dim, 0.0f);
        }
    }
}

/* gdp_prep on bf16 x/q/k/v, a wave (32 lanes) a (token, head) -- the design of PR #1394's
 * libr4d/r4d_gdp.hip key normalisation (hazyumps): lane l holds key/query columns 4(l + 32i) .. +3
 * (i < NK) as one 8-byte load each, so a 128-wide vector is one coalesced 256-byte access, and its
 * sum of squares is the lane's four products added in column order, then the fixed xor butterfly
 * (16, 8, 4, 2, 1) of gen_wave_sum32 -- the same order on every run, identical in every lane, no
 * atomics. That order is the only difference from the generic kernel's serial sum; everything else
 * (1 / sqrtf(sum + eps), val * scale, the gates, the zeros, the f32_to_bf16 stores) is the same
 * operation. The token's query and its U <= 4 keys and values are loaded before the first
 * reduction; v is copied as 4-byte pairs. Every store of one (row, head) is one contiguous run, and
 * the eight waves of a block are eight consecutive (token, head) pairs. g's chunk-local cumsum is
 * computed here too (see below), so this form needs no second kernel. */
template <int NK>
__global__ __launch_bounds__(256) void gdp_prep_tokens_bf16_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ av, const void* __restrict__ bv,
    const void* __restrict__ alog, const void* __restrict__ dtb, const int* __restrict__ cu,
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    float* __restrict__ g, float* __restrict__ beta, GdpPrepMeta m) {
    constexpr int UMAX = 4;
    const int lane = threadIdx.x & 31;
    const long wv = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wv >= (long)m.M * m.H) return;
    const long t = wv / m.H;
    const int h = (int)(wv - t * m.H);
    const int K = m.K, V = m.V, U = m.U;
    const long qdim = (long)m.H * K;
    const long kdim = (long)m.H * U * K;
    const uint16_t* xr = x + t * m.x_row;

    /* The token's vectors, all loads first: q, the U keys, then the U value pairs. */
    uint2 qw[NK], kw[UMAX][NK];
    uint32_t vw[UMAX];
#pragma unroll
    for (int i = 0; i < NK; ++i) {
        const int d0 = 4 * (lane + 32 * i);
        qw[i] = d0 < K ? *(const uint2*)(xr + (long)h * K + d0) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int j = 0; j < UMAX; ++j) {
        if (j < U) {
            const long kc = qdim + (long)(h * U + j) * K;
#pragma unroll
            for (int i = 0; i < NK; ++i) {
                const int d0 = 4 * (lane + 32 * i);
                kw[j][i] = d0 < K ? *(const uint2*)(xr + kc + d0) : make_uint2(0u, 0u);
            }
            const long vc = qdim + kdim + (long)(h * U + j) * V;
            vw[j] = 2 * lane < V ? *(const uint32_t*)(xr + vc + 2 * lane) : 0u;
        }
    }

    /* g, cumsum included, so the fast path is one launch. The raw log decay of token t' is
     * g0(t') at its expanded row U t' (zeros at j > 0), and the chunk-local cumsum walk adds those
     * rows in order from 0.0f, restarting every `chunk` rows from the sequence's first row. An
     * added zero changes nothing (the sum is never -0: it starts at +0), so row U t + j's value
     * is the in-order sum of g0 over the tokens of its chunk up to t -- or +0 when j > 0 has
     * crossed into a chunk where no j = 0 row has come yet. The wave recomputes those g0 (a lane
     * a token, the same expression, so the same bits) and adds them in token order through
     * shuffles, the serial walk's exact sequence of f32 adds; the j > 0 rows then add their j
     * zeros as the walk did. A token in no sequence keeps the raw value. */
    {
        const float al = ((const float*)alog)[(long)h * m.alog_stride];
        const float dt = ((const float*)dtb)[(long)h * m.dtb_stride];
        auto g0_of = [&](long tt) {
            const float aval = gdp_ld(m.adt, av, tt * m.a_row + (long)h * m.a_col);
            float g0 = -expf(al) * gdp_softplus(aval + dt, m.sp_thr);
            if (m.has_lower && g0 < m.lower) g0 = m.lower;
            return g0;
        };
        /* The token's sequence: the last whose (rebased) start is at or before t. */
        const long base = (long)cu[0];
        int lo = 0, hi = m.N - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if ((long)cu[(long)mid * m.cu_stride] - base <= t) lo = mid;
            else hi = mid - 1;
        }
        long t0 = (long)cu[(long)lo * m.cu_stride] - base;
        long t1 = (long)cu[(long)(lo + 1) * m.cu_stride] - base;
        if (t0 < 0) t0 = 0;
        if (t1 > m.M) t1 = m.M;
        const bool inseq = t >= t0 && t < t1;
        const long r0 = (long)U * (t - t0);            /* j = 0's row, sequence-relative */
        float S = 0.0f;
        if (inseq) {
            const long c0 = r0 - r0 % m.chunk;          /* its chunk's first row */
            const long tf = t0 + (c0 + U - 1) / U;      /* the chunk's first token */
            const long cnt = t - tf + 1;
            for (long b0 = 0; b0 < cnt; b0 += 32) {
                const float gv = b0 + lane < cnt ? g0_of(tf + b0 + lane) : 0.0f;
                const int nb = cnt - b0 < 32 ? (int)(cnt - b0) : 32;
                for (int i = 0; i < nb; ++i) S += __shfl(gv, i, 32);
            }
        }
        /* Lane j < U: expanded row U t + j's g and beta. */
        if (lane < U) {
            const int j = lane;
            const long e = (long)U * t + j;
            float gval;
            if (!inseq) {
                gval = j == 0 ? g0_of(t) : 0.0f;
            } else if ((r0 + j) / m.chunk == r0 / m.chunk) {
                gval = S;
                for (int z = 0; z < j; ++z) gval += 0.0f;
            } else {
                gval = 0.0f;   /* restarted at +0, only zeros added since */
            }
            g[e * m.g_row + h * m.g_head] = gval;
            const float bval = gdp_ld(m.bdt, bv, t * m.b_row + (long)(h * U + j) * m.b_col);
            beta[e * m.beta_row + h * m.beta_head] = 1.0f / (1.0f + expf(-bval));
        }
    }
    if (U > UMAX) return;   /* never: the launcher routes U > 4 to the generic kernel */

    float qn[4 * NK];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < NK; ++i) {
        qn[4 * i + 0] = bf16w_lo(qw[i].x);
        qn[4 * i + 1] = bf16w_hi(qw[i].x);
        qn[4 * i + 2] = bf16w_lo(qw[i].y);
        qn[4 * i + 3] = bf16w_hi(qw[i].y);
#pragma unroll
        for (int c = 0; c < 4; ++c) sq += qn[4 * i + c] * qn[4 * i + c];
    }
    sq = gen_wave_sum32(sq);
    const float qs = 1.0f / sqrtf(sq + m.l2_eps);

#pragma unroll
    for (int j = 0; j < UMAX; ++j) {
        if (j >= U) break;
        const long e = (long)U * t + j;
        float kn[4 * NK];
        float sk = 0.0f;
#pragma unroll
        for (int i = 0; i < NK; ++i) {
            kn[4 * i + 0] = bf16w_lo(kw[j][i].x);
            kn[4 * i + 1] = bf16w_hi(kw[j][i].x);
            kn[4 * i + 2] = bf16w_lo(kw[j][i].y);
            kn[4 * i + 3] = bf16w_hi(kw[j][i].y);
#pragma unroll
            for (int c = 0; c < 4; ++c) sk += kn[4 * i + c] * kn[4 * i + c];
        }
        sk = gen_wave_sum32(sk);
        const float ks = 1.0f / sqrtf(sk + m.l2_eps);
        uint16_t* kr = k + e * m.k_row + (long)h * m.k_head;
        uint16_t* qr = q + e * m.q_row + (long)h * m.q_head;
        const bool last = j == U - 1;
#pragma unroll
        for (int i = 0; i < NK; ++i) {
            const int d0 = 4 * (lane + 32 * i);
            if (d0 < K) {
                uint2 ko, qo;
                ko.x = (uint32_t)f32_to_bf16(kn[4 * i + 0] * ks) |
                       ((uint32_t)f32_to_bf16(kn[4 * i + 1] * ks) << 16);
                ko.y = (uint32_t)f32_to_bf16(kn[4 * i + 2] * ks) |
                       ((uint32_t)f32_to_bf16(kn[4 * i + 3] * ks) << 16);
                *(uint2*)(kr + d0) = ko;
                if (last) {
                    qo.x = (uint32_t)f32_to_bf16(qn[4 * i + 0] * qs) |
                           ((uint32_t)f32_to_bf16(qn[4 * i + 1] * qs) << 16);
                    qo.y = (uint32_t)f32_to_bf16(qn[4 * i + 2] * qs) |
                           ((uint32_t)f32_to_bf16(qn[4 * i + 3] * qs) << 16);
                } else {
                    qo = make_uint2(0u, 0u);
                }
                *(uint2*)(qr + d0) = qo;
            }
        }
        if (2 * lane < V) {
            /* bf16 -> f32 -> bf16, the generic kernel's gdp_ld/gdp_st round trip (a signalling
             * NaN comes out quiet there too). */
            const uint32_t w = vw[j];
            const uint32_t o = (uint32_t)f32_to_bf16(bf16w_lo(w)) |
                               ((uint32_t)f32_to_bf16(bf16w_hi(w)) << 16);
            *(uint32_t*)(v + e * m.v_row + (long)h * m.v_head + 2 * lane) = o;
        }
    }
}

/* The generic path's chunk-local inclusive cumsum of g (the wave form folds it into its own
 * kernel), one thread a chunk rather than a whole (sequence, head):
 * chunks restart the sum, so they are independent, and a long prefill's 3 x 2048 rows no longer
 * walk serially through one thread's dependent loads. The launch is a thread an (expanded row,
 * head); the thread finds its token's sequence by binary search over cu (cumulative, so
 * non-decreasing) and works only if its row starts a chunk of that sequence. It then adds the
 * chunk's rows in order from 0.0f, exactly as the serial walk did (bit-identical), with the loads
 * issued GDP_CS_B at a time ahead of the adds. Rows outside every sequence keep their raw value,
 * as before. */
constexpr int GDP_CS_B = 32;

__global__ __launch_bounds__(256) void gdp_prep_cumsum_chunks_kernel(
    float* __restrict__ g, const int* __restrict__ cu, GdpPrepMeta m) {
    const long th = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long rows = (long)m.U * m.M;
    if (th >= rows * m.H) return;
    const long e = th / m.H;
    const long h = th - e * m.H;
    const long t = e / m.U;
    const long base = (long)cu[0];
    /* The last sequence s in [0, N) whose start is at or before t. */
    int lo = 0, hi = m.N - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if ((long)cu[(long)mid * m.cu_stride] - base <= t) lo = mid;
        else hi = mid - 1;
    }
    const long s = lo;
    long t0 = (long)cu[s * m.cu_stride] - base;
    long t1 = (long)cu[(s + 1) * m.cu_stride] - base;
    if (t0 < 0) t0 = 0;
    if (t1 > m.M) t1 = m.M;
    if (t < t0 || t >= t1) return;
    const long es = (long)m.U * t0, ee = (long)m.U * t1;
    if ((e - es) % m.chunk != 0) return;
    const long c0 = e;
    const long c1 = c0 + m.chunk < ee ? c0 + m.chunk : ee;
    float* gp = g + h * m.g_head;
    float acc = 0.0f;
    for (long e0 = c0; e0 < c1; e0 += GDP_CS_B) {
        float val[GDP_CS_B];
#pragma unroll
        for (int i = 0; i < GDP_CS_B; ++i)
            if (e0 + i < c1) val[i] = gp[(e0 + i) * m.g_row];
#pragma unroll
        for (int i = 0; i < GDP_CS_B; ++i) {
            if (e0 + i < c1) {
                acc += val[i];
                gp[(e0 + i) * m.g_row] = acc;
            }
        }
    }
}

/* ------------------------------------------------------------------ gdp_recurrent_update */

struct GdpRecMeta {
    long x_row, x_col, a_row, a_col, b_row, b_col;
    long alog_stride, dtb_stride;
    long ss0, ss1, ss2, ss3;
    long is0, is1, nacc_stride, cu_stride;
    long o_row, o_head, o_dim;
    int H, K, V, U, M, N, slots, width;
    uint32_t xdt, adt, bdt, odt;
    float scale, l2_eps, sp_thr, lower;
    int has_lower;
    /* state_form anchor (rad_gdp_anchor.h): records of `rec` floats, `tmax` a head's block. */
    int anchor, tmax;
    long rec;
};

/* The anchor form's slots for a sequence: column 0 the committed state, column 3 the records. */
__device__ __forceinline__ void gdp_anchor_slots(const int* __restrict__ sidx, const GdpRecMeta& m,
                                                 int seq, int* anc, int* fac) {
    const int a = sidx[(long)seq * m.is0 + (long)RAD_GDP_ANCHOR_COL * m.is1];
    const int f = sidx[(long)seq * m.is0 + (long)RAD_GDP_RECORD_COL * m.is1];
    *anc = (a >= 0 && a < m.slots) ? a : -1;
    *fac = (f >= 0 && f < m.slots) ? f : -1;
}

/* Records to replay: num_accepted clamped to [0, tmax] (the host refuses nothing it cannot see). */
__device__ __forceinline__ int gdp_anchor_na(const int* __restrict__ nacc, const GdpRecMeta& m,
                                             int seq) {
    int na = nacc ? nacc[(long)seq * m.nacc_stride] : 1;
    if (na < 0) na = 0;
    return na < m.tmax ? na : m.tmax;
}

__global__ void gdp_recurrent_update_kernel(
    const void* __restrict__ x, const void* __restrict__ av, const void* __restrict__ bv,
    const void* __restrict__ alog, const void* __restrict__ dtb,
    float* __restrict__ state, const int* __restrict__ sidx,
    const int* __restrict__ nacc, const int* __restrict__ cu,
    void* __restrict__ o, GdpRecMeta m) {
    const int seq = blockIdx.x, head = blockIdx.y;
    const int e = threadIdx.x;
    if (e >= m.V) return;
    const long bos = (long)cu[(long)seq * m.cu_stride];
    const long eos = (long)cu[(long)(seq + 1) * m.cu_stride];
    long t0 = bos < 0 ? 0 : bos;
    long t1 = eos > m.M ? m.M : eos;
    if (t1 <= t0) return;

    const int na = nacc ? nacc[(long)seq * m.nacc_stride] : 1;
    const long rdcol = na > 0 ? (long)((na - 1 < m.width) ? (na - 1) : (m.width - 1)) : -1;
    int rslot = rdcol >= 0 ? sidx[(long)seq * m.is0 + rdcol * m.is1] : -1;
    int anc = -1, fac = -1;
    if (m.anchor) {
        gdp_anchor_slots(sidx, m, seq, &anc, &fac);
        rslot = anc;
    }

    GEN_DYN_LDS(float, smem);
    float* srow = smem + (long)e * m.K;
    if (rslot >= 0 && rslot < m.slots) {
        const long base = (long)rslot * m.ss0 + (long)head * m.ss1 + (long)e * m.ss2;
        for (int d = 0; d < m.K; ++d) srow[d] = state[base + (long)d * m.ss3];
    } else {
        for (int d = 0; d < m.K; ++d) srow[d] = 0.0f;
    }

    /* The anchor form: the previous step's accepted records onto the committed state, which is
     * written back; every thread has read its records before any token writes this step's. */
    const bool keep = m.anchor && anc >= 0 && fac >= 0;
    const long fb = keep ? (long)fac * m.ss0 + (long)head * m.ss1 : 0;
    if (keep) {
        const int nrep = gdp_anchor_na(nacc, m, seq);
        for (int i = 0; i < nrep; ++i) {
            const long rb = fb + (long)i * m.rec;
            const float dec = expf(state[rb]);
            for (int d = 0; d < m.K; ++d) srow[d] *= dec;
            for (int j = 0; j < m.U; ++j) {
                const long kb = rb + 1 + (long)j * (m.K + m.V + 1);
                float pred = 0.0f;
                for (int d = 0; d < m.K; ++d) pred += srow[d] * state[kb + d];
                const float u = state[kb + m.K + m.V] * (state[kb + m.K + e] - pred);
                for (int d = 0; d < m.K; ++d) srow[d] += u * state[kb + d];
            }
        }
        const long base = (long)anc * m.ss0 + (long)head * m.ss1 + (long)e * m.ss2;
        for (int d = 0; d < m.K; ++d) state[base + (long)d * m.ss3] = srow[d];
    }
    if (m.anchor) __syncthreads();

    const float al = ((const float*)alog)[(long)head * m.alog_stride];
    const float dtbh = ((const float*)dtb)[(long)head * m.dtb_stride];
    const long qdim = (long)m.H * m.K;
    const long kdim = (long)m.H * m.U * m.K;

    for (long t = t0; t < t1; ++t) {
        const float aval = gdp_ld(m.adt, av, t * m.a_row + (long)head * m.a_col);
        float g0 = -expf(al) * gdp_softplus(aval + dtbh, m.sp_thr);
        if (m.has_lower && g0 < m.lower) g0 = m.lower;
        const bool rec_t = keep && t - bos < m.tmax;
        const long rb = fb + (t - bos) * m.rec;
        if (rec_t && e == 0) state[rb] = g0;
        const float dec = expf(g0);
        for (int d = 0; d < m.K; ++d) srow[d] *= dec;

        for (int j = 0; j < m.U; ++j) {
            const long kc = qdim + (long)(head * m.U + j) * m.K;
            const long kbase = t * m.x_row + kc * m.x_col;
            float sk = 0.0f;
            for (int d = 0; d < m.K; ++d) {
                const float kv = gdp_ld(m.xdt, x, kbase + (long)d * m.x_col);
                sk += kv * kv;
            }
            const float ik = 1.0f / sqrtf(sk + m.l2_eps);
            float pred = 0.0f;
            for (int d = 0; d < m.K; ++d) {
                const float kv = gdp_ld(m.xdt, x, kbase + (long)d * m.x_col) * ik;
                pred += srow[d] * kv;
            }
            const float bval = gdp_ld(m.bdt, bv, t * m.b_row + (long)(head * m.U + j) * m.b_col);
            const float beta = 1.0f / (1.0f + expf(-bval));
            const long vc = qdim + kdim + (long)(head * m.U + j) * m.V;
            const float vval = gdp_ld(m.xdt, x, t * m.x_row + (vc + e) * m.x_col);
            if (rec_t) {
                const long kb = rb + 1 + (long)j * (m.K + m.V + 1);
                state[kb + m.K + e] = vval;
                if (e == 0) {
                    for (int d = 0; d < m.K; ++d)
                        state[kb + d] = gdp_ld(m.xdt, x, kbase + (long)d * m.x_col) * ik;
                    state[kb + m.K + m.V] = beta;
                }
            }
            const float u = beta * (vval - pred);
            for (int d = 0; d < m.K; ++d) {
                const float kv = gdp_ld(m.xdt, x, kbase + (long)d * m.x_col) * ik;
                srow[d] += u * kv;
            }
        }

        const long qbase = t * m.x_row + (long)head * m.K * m.x_col;
        float sq = 0.0f;
        for (int d = 0; d < m.K; ++d) {
            const float qv = gdp_ld(m.xdt, x, qbase + (long)d * m.x_col);
            sq += qv * qv;
        }
        const float iq = 1.0f / sqrtf(sq + m.l2_eps);
        float outv = 0.0f;
        for (int d = 0; d < m.K; ++d) {
            const float qv = gdp_ld(m.xdt, x, qbase + (long)d * m.x_col) * iq;
            outv += srow[d] * (m.scale * qv);
        }
        gdp_st(m.odt, o, t * m.o_row + (long)head * m.o_head + (long)e * m.o_dim, outv);

        if (m.anchor) continue;   /* the anchor form keeps records, not states */
        long tlocal = t - bos;
        if (tlocal < 0) tlocal = 0;
        const long wcol = tlocal < m.width ? tlocal : m.width - 1;
        const int wslot = sidx[(long)seq * m.is0 + wcol * m.is1];
        if (wslot >= 0 && wslot < m.slots) {
            const long base = (long)wslot * m.ss0 + (long)head * m.ss1 + (long)e * m.ss2;
            for (int d = 0; d < m.K; ++d) state[base + (long)d * m.ss3] = srow[d];
        }
    }
}

/* Row-split decode recurrence: the fast path. gdp_recurrent_update_kernel above stays the
 * fallback for what this does not cover (head_k > GDP_RS_L * GDP_RS_KPL, num_householder >
 * GDP_RS_UMAX). The state of a (sequence, head) is V independent rows; after the decay every
 * householder step is
 *     pred = S[e] . k_j,   S[e] += beta_j (v_j[e] - pred) k_j,
 * and the output is out[e] = S[e] . (scale q). So a block takes GDP_RS_THREADS / L rows of one
 * head and L lanes split each row's K columns: lane l of a row keeps columns d = 4 (l + L i) + c
 * (i < KPL / 4, c < 4) of the row in registers for the whole call, reads the same columns of every
 * k_j and of q itself, and every dot product (the l2 norms too) is a fixed per-lane order
 * followed by a fixed xor butterfly over the row's L lanes. Every lane of a row therefore holds the
 * same bits, and repeated runs are bit-identical. Rows share nothing: no LDS, no barrier, no
 * atomics. The element updates (decay, S += u k, the q and k scaling) round exactly as the
 * reference's do; only the association of the K-term sums differs.
 *
 * The same shape as libr4d's gdn decode kernel (state rows in registers, a v row split over a few
 * lanes closed by a short exchange, v rows spread over workgroups), with eight lanes a row rather
 * than two: one sequence at TP4 is 6 heads, so the latency of one token's chain matters more here
 * than the throughput of many.
 *
 * XV: x, a, b and o are bf16, x has unit column stride and 4-element aligned rows (a lane moves 4
 * columns a load, and no load branches on a dtype). SV: state rows are 16-byte aligned with unit
 * column stride. FULL: K == L KPL, every column a lane keeps is real. UC > 0: U == UC. */
constexpr int GDP_RS_THREADS = 64;
constexpr int GDP_RS_UMAX = 4;   /* householder steps a token keeps in registers */
constexpr int GDP_RS_L = 8;      /* lanes a state row */
constexpr int GDP_RS_KPL = 16;   /* state columns a lane keeps */

template <int L>
__device__ __forceinline__ float gdp_rs_sum(float v) {
    static_assert(L == 2 || L == 4 || L == 8 || L == 16 || L == 32, "lanes a row");
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
    /* DPP row_xmask:m -- lane i reads lane i ^ m inside its row of 16. */
    if constexpr (L >= 2)
        v += __int_as_float(
            __builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    if constexpr (L >= 4)
        v += __int_as_float(
            __builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    if constexpr (L >= 8)
        v += __int_as_float(
            __builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    if constexpr (L >= 16)
        v += __int_as_float(
            __builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    if constexpr (L >= 32) v += __shfl_xor(v, 16, 32);
#else
#pragma unroll
    for (int msk = 1; msk < L; msk <<= 1) v += __shfl_xor(v, msk, L);
#endif
    return v;
}

/* sum_i a[i] b[i] over a lane's KPL columns: four interleaved partial sums, then the row. */
template <int L, int KPL>
__device__ __forceinline__ float gdp_rs_dot(const float* a, const float* b) {
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
    for (int i = 0; i < KPL; i += 4) {
        p0 += a[i + 0] * b[i + 0];
        p1 += a[i + 1] * b[i + 1];
        p2 += a[i + 2] * b[i + 2];
        p3 += a[i + 3] * b[i + 3];
    }
    return gdp_rs_sum<L>((p0 + p1) + (p2 + p3));
}

/* The raw bf16 words of columns d0 .. d0 + 3 of a unit-stride bf16 vector, column d0 at element
 * `off` (4-element aligned): w[0] holds d0, d0 + 1 and w[1] holds d0 + 2, d0 + 3. */
template <bool FULL>
__device__ __forceinline__ void gdp_rs_raw4(const void* __restrict__ x, long off, int d0, int K,
                                            uint32_t* w) {
    if (FULL || d0 < K) {
        const uint2 v = *(const uint2*)((const uint16_t*)x + off);
        w[0] = v.x;
        w[1] = v.y;
    } else {
        w[0] = w[1] = 0u;
    }
}

/* Columns d0 .. d0 + 3 of an x vector of any float dtype and column stride, column d0 at element
 * `off`; columns at or past K read as 0. */
__device__ __forceinline__ void gdp_rs_ld4(const void* __restrict__ x, uint32_t dt, long off,
                                           long col, int d0, int K, float* r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) r[c] = d0 + c < K ? gdp_ld(dt, x, off + (long)c * col) : 0.0f;
}

/* The anchor form's replay (rad_gdp_anchor.h), the first of its two launches: per (sequence,
 * head), the previous step's first num_accepted records onto the committed state in column 0's
 * slot, written back. The row split is the token kernel's below, and a record is applied with the
 * token kernel's arithmetic in its order (decay by expf(g), then per step u = beta (v - S . k),
 * S += u k), so an accepted token's state is bit for bit the one its verify computed. A separate
 * launch because every row block of a head reads the records' shared key, decay and beta, which
 * the token launch overwrites; the stream orders the two. */
template <int L, int KPL, bool SV, bool FULL>
__global__ __launch_bounds__(GDP_RS_THREADS) void gdp_anchor_replay_kernel(
    float* __restrict__ state, const int* __restrict__ sidx, const int* __restrict__ nacc,
    const int* __restrict__ cu, GdpRecMeta m) {
    static_assert(KPL % 4 == 0 && GDP_RS_THREADS % L == 0, "row split");
    constexpr int RB = GDP_RS_THREADS / L;
    constexpr int NC = KPL / 4;
    const int lane = (int)threadIdx.x % L;
    const int e = (int)blockIdx.x * RB + (int)threadIdx.x / L;
    const int head = (int)blockIdx.y, seq = (int)blockIdx.z;
    if (e >= m.V) return;
    const long bos = (long)cu[(long)seq * m.cu_stride];
    const long eos = (long)cu[(long)(seq + 1) * m.cu_stride];
    const long t0 = bos < 0 ? 0 : bos;
    const long t1 = eos > m.M ? m.M : eos;
    if (t1 <= t0) return;   /* as the token kernel: a sequence with no rows is left alone */
    int anc, fac;
    gdp_anchor_slots(sidx, m, seq, &anc, &fac);
    const int na = gdp_anchor_na(nacc, m, seq);
    if (anc < 0 || fac < 0 || na == 0) return;
    float* sp = state + (long)anc * m.ss0 + (long)head * m.ss1 + (long)e * m.ss2;
    const float* fb = state + (long)fac * m.ss0 + (long)head * m.ss1;
    float S[KPL], kn[KPL];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int d0 = 4 * (lane + L * i);
        if constexpr (SV) {
            const float4 w = (FULL || d0 < m.K) ? *(const float4*)(sp + d0)
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            S[4 * i + 0] = w.x;
            S[4 * i + 1] = w.y;
            S[4 * i + 2] = w.z;
            S[4 * i + 3] = w.w;
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                S[4 * i + c] = (FULL || d0 + c < m.K) ? sp[(long)(d0 + c) * m.ss3] : 0.0f;
        }
    }
    for (int r = 0; r < na; ++r) {
        const float* rp = fb + (long)r * m.rec;
        const float dec = expf(rp[0]);
#pragma unroll
        for (int i = 0; i < KPL; ++i) S[i] *= dec;
        for (int j = 0; j < m.U; ++j) {
            const float* kp = rp + 1 + (long)j * (m.K + m.V + 1);
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int d0 = 4 * (lane + L * i);
#pragma unroll
                for (int c = 0; c < 4; ++c) kn[4 * i + c] = (FULL || d0 + c < m.K) ? kp[d0 + c] : 0.0f;
            }
            const float u = kp[m.K + m.V] * (kp[m.K + e] - gdp_rs_dot<L, KPL>(S, kn));
#pragma unroll
            for (int i = 0; i < KPL; ++i) {
                if (FULL || 4 * (lane + L * (i / 4)) + (i % 4) < m.K) S[i] += u * kn[i];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int d0 = 4 * (lane + L * i);
        if constexpr (SV) {
            if (FULL || d0 < m.K)
                *(float4*)(sp + d0) = make_float4(S[4 * i + 0], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (FULL || d0 + c < m.K) sp[(long)(d0 + c) * m.ss3] = S[4 * i + c];
        }
    }
}

/* ANC: the anchor form's token launch. The initial state is column 0's slot (the replay above has
 * advanced it), no state is written, and each token leaves its record in column 3's slot: the key,
 * decay and beta by the first row block's first row, each value row by its own row. */
template <int L, int KPL, bool XV, bool SV, bool FULL, int UC, bool ANC>
__global__ __launch_bounds__(GDP_RS_THREADS) void gdp_recurrent_rows_kernel(
    const void* __restrict__ x, const void* __restrict__ av, const void* __restrict__ bv,
    const void* __restrict__ alog, const void* __restrict__ dtb,
    float* __restrict__ state, const int* __restrict__ sidx,
    const int* __restrict__ nacc, const int* __restrict__ cu,
    void* __restrict__ o, GdpRecMeta m) {
    static_assert(KPL % 4 == 0 && GDP_RS_THREADS % L == 0 && UC <= GDP_RS_UMAX, "row split");
    constexpr int RB = GDP_RS_THREADS / L;
    constexpr int NC = KPL / 4;
    constexpr int UN = UC > 0 ? UC : GDP_RS_UMAX;  /* unrolled householder steps */
    const int U = UC > 0 ? UC : m.U;
    const int lane = (int)threadIdx.x % L;
    const int e = (int)blockIdx.x * RB + (int)threadIdx.x / L;
    /* blockIdx.z is read, so the compiler masks .y out of gfx12's shared TTMP7 (libr4d's gdn
     * kernel met .y left unmasked when .z was unused). */
    const int head = (int)blockIdx.y, seq = (int)blockIdx.z;
    if (e >= m.V) return;  /* a row's L lanes leave together */

    /* The loads that depend only on (seq, head) go out together. */
    const long bos = (long)cu[(long)seq * m.cu_stride];
    const long eos = (long)cu[(long)(seq + 1) * m.cu_stride];
    const int na = nacc ? nacc[(long)seq * m.nacc_stride] : 1;
    const float al = ((const float*)alog)[(long)head * m.alog_stride];
    const float dtbh = ((const float*)dtb)[(long)head * m.dtb_stride];
    const long t0 = bos < 0 ? 0 : bos;
    const long t1 = eos > m.M ? m.M : eos;
    if (t1 <= t0) return;
    const long qdim = (long)m.H * m.K;
    const long kdim = (long)m.H * U * m.K;
    const long rbase = (long)head * m.ss1 + (long)e * m.ss2;

    /* A token's inputs: k_j, v_j[e], b_j, q, a and its write slot. None depends on the state, so
     * the first token's are requested before the state is, and token t + 1's as soon as token t
     * is done with the registers. With XV they are kept as raw bf16 words and widened only when
     * the token is computed, so nothing between a load and the token loop waits on it. */
    float kn[UN][KPL], vv[UN], bb[UN], qn[KPL], aval;
    uint32_t kw[UN][2 * NC], qw[2 * NC], vw[UN], bw[UN], aw;
    int wslot;
    /* A zero the compiler cannot prove uniform. a and b are the same for every lane, and a
     * uniform load is moved to a scalar register (v_readfirstlane) right where it is issued,
     * which waits for it there; indexed by vz they stay vector loads, waited on at use. */
    long vz = 0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (XV) {
        int z;
        asm volatile("v_mov_b32 %0, 0" : "=v"(z));
        vz = z;
    }
#endif
    auto load_token = [&](long t) {
        long tlocal = t - bos;
        if (tlocal < 0) tlocal = 0;
        const long wcol = tlocal < m.width ? tlocal : m.width - 1;
        wslot = sidx[(long)seq * m.is0 + wcol * m.is1];
        const long xb = t * m.x_row;
#pragma unroll
        for (int j = 0; j < UN; ++j) {
            if (UC > 0 || j < U) {
                const long kc = qdim + (long)(head * U + j) * m.K;
                const long vc = qdim + kdim + (long)(head * U + j) * m.V;
                const long bo = t * m.b_row + (long)(head * U + j) * m.b_col;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const int d0 = 4 * (lane + L * i);
                    if constexpr (XV)
                        gdp_rs_raw4<FULL>(x, xb + kc + d0, d0, m.K, &kw[j][2 * i]);
                    else
                        gdp_rs_ld4(x, m.xdt, xb + (kc + d0) * m.x_col, m.x_col, d0, m.K,
                                   &kn[j][4 * i]);
                }
                if constexpr (XV) {
                    vw[j] = ((const uint16_t*)x)[xb + vc + e];
                    bw[j] = ((const uint16_t*)bv)[bo + vz];
                } else {
                    vv[j] = gdp_ld(m.xdt, x, xb + (vc + e) * m.x_col);
                    bb[j] = gdp_ld(m.bdt, bv, bo);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int d0 = 4 * (lane + L * i);
            if constexpr (XV)
                gdp_rs_raw4<FULL>(x, xb + (long)head * m.K + d0, d0, m.K, &qw[2 * i]);
            else
                gdp_rs_ld4(x, m.xdt, xb + ((long)head * m.K + d0) * m.x_col, m.x_col, d0, m.K,
                           &qn[4 * i]);
        }
        const long ao = t * m.a_row + (long)head * m.a_col;
        if constexpr (XV) aw = ((const uint16_t*)av)[ao + vz];
        else aval = gdp_ld(m.adt, av, ao);
    };
    load_token(t0);

    /* No read column (na <= 0) or an absent read slot starts from zeros. Column 0 and slot 0
     * (both always exist) are read in their place and discarded, so no branch splits these loads
     * from the token's. */
    const long rdcol = ANC ? 0
                           : na > 0 ? (long)((na - 1 < m.width) ? (na - 1) : (m.width - 1)) : -1;
    const int rslot = sidx[(long)seq * m.is0 + (rdcol > 0 ? rdcol : 0) * m.is1];
    const bool rok = rdcol >= 0 && rslot >= 0 && rslot < m.slots;
    /* ANC: the record slot, and whether the first row of the head's first row block writes the
     * shared parts of each record. */
    int fslot = -1;
    if constexpr (ANC) {
        int anc_unused;
        gdp_anchor_slots(sidx, m, seq, &anc_unused, &fslot);
        if (!rok) fslot = -1;
    }
    const bool rec_lead = ANC && blockIdx.x == 0 && (int)threadIdx.x / L == 0;
    float* const fbp = (ANC && fslot >= 0) ? state + (long)fslot * m.ss0 + (long)head * m.ss1
                                           : nullptr;
    const float* rsp = state + (long)(rok ? rslot : 0) * m.ss0 + rbase;
    float S[KPL];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int d0 = 4 * (lane + L * i);
        if constexpr (SV) {
            const float4 w = (FULL || d0 < m.K) ? *(const float4*)(rsp + d0)
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            S[4 * i + 0] = w.x;
            S[4 * i + 1] = w.y;
            S[4 * i + 2] = w.z;
            S[4 * i + 3] = w.w;
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c)
                S[4 * i + c] = (FULL || d0 + c < m.K) ? rsp[(long)(d0 + c) * m.ss3] : 0.0f;
        }
    }
    const float eal = expf(al);
    if (!rok) {
#pragma unroll
        for (int i = 0; i < KPL; ++i) S[i] = 0.0f;
    }

    for (long t = t0; t < t1; ++t) {
        if constexpr (XV) {
#pragma unroll
            for (int j = 0; j < UN; ++j) {
                if (UC > 0 || j < U) {
#pragma unroll
                    for (int i = 0; i < 2 * NC; ++i) {
                        kn[j][2 * i] = bf16w_lo(kw[j][i]);
                        kn[j][2 * i + 1] = bf16w_hi(kw[j][i]);
                    }
                    vv[j] = bf16_to_f32((uint16_t)vw[j]);
                    bb[j] = bf16_to_f32((uint16_t)bw[j]);
                }
            }
#pragma unroll
            for (int i = 0; i < 2 * NC; ++i) {
                qn[2 * i] = bf16w_lo(qw[i]);
                qn[2 * i + 1] = bf16w_hi(qw[i]);
            }
            aval = bf16_to_f32((uint16_t)aw);
        }
        float g0 = -eal * gdp_softplus(aval + dtbh, m.sp_thr);
        if (m.has_lower && g0 < m.lower) g0 = m.lower;
        const float dec = expf(g0);
        float beta[UN];
#pragma unroll
        for (int j = 0; j < UN; ++j) {
            if (UC > 0 || j < U) {
                beta[j] = 1.0f / (1.0f + expf(-bb[j]));
                const float ik = 1.0f / sqrtf(gdp_rs_dot<L, KPL>(kn[j], kn[j]) + m.l2_eps);
#pragma unroll
                for (int i = 0; i < KPL; ++i) kn[j][i] *= ik;
            }
        }
        if constexpr (ANC) {
            /* This token's record, exactly the values its update below uses. */
            if (fbp && t - bos < m.tmax) {
                float* rp = fbp + (t - bos) * m.rec;
                if (rec_lead && lane == 0) rp[0] = g0;
#pragma unroll
                for (int j = 0; j < UN; ++j) {
                    if (UC > 0 || j < U) {
                        float* kp = rp + 1 + (long)j * (m.K + m.V + 1);
                        if (lane == 0) kp[m.K + e] = vv[j];
                        if (rec_lead) {
                            if (lane == 0) kp[m.K + m.V] = beta[j];
#pragma unroll
                            for (int i = 0; i < NC; ++i) {
                                const int d0 = 4 * (lane + L * i);
#pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (FULL || d0 + c < m.K) kp[d0 + c] = kn[j][4 * i + c];
                            }
                        }
                    }
                }
            }
        }
        {
            const float iq = 1.0f / sqrtf(gdp_rs_dot<L, KPL>(qn, qn) + m.l2_eps);
#pragma unroll
            for (int i = 0; i < KPL; ++i) qn[i] = m.scale * (qn[i] * iq);
        }

#pragma unroll
        for (int i = 0; i < KPL; ++i) S[i] *= dec;
#pragma unroll
        for (int j = 0; j < UN; ++j) {
            if (UC > 0 || j < U) {
                const float u = beta[j] * (vv[j] - gdp_rs_dot<L, KPL>(S, kn[j]));
#pragma unroll
                for (int i = 0; i < KPL; ++i) {
                    /* An absent column stays 0 even when u is not finite. */
                    if (FULL || 4 * (lane + L * (i / 4)) + (i % 4) < m.K) S[i] += u * kn[j][i];
                }
            }
        }
        const float acc = gdp_rs_dot<L, KPL>(S, qn);
        if (lane == 0) {
            const long oo = t * m.o_row + (long)head * m.o_head + (long)e * m.o_dim;
            if constexpr (XV) ((uint16_t*)o)[oo] = f32_to_bf16(acc);
            else gdp_st(m.odt, o, oo, acc);
        }

        if (!ANC && wslot >= 0 && wslot < m.slots) {
            float* sp = state + (long)wslot * m.ss0 + rbase;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int d0 = 4 * (lane + L * i);
                if constexpr (SV) {
                    if (FULL || d0 < m.K)
                        *(float4*)(sp + d0) =
                            make_float4(S[4 * i + 0], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
                } else {
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        if (FULL || d0 + c < m.K) sp[(long)(d0 + c) * m.ss3] = S[4 * i + c];
                }
            }
        }
        if (t + 1 < t1) load_token(t + 1);
    }
}

typedef void (*GdpRowsFn)(const void*, const void*, const void*, const void*, const void*,
                          float*, const int*, const int*, const int*, void*, GdpRecMeta);
typedef void (*GdpReplayFn)(float*, const int*, const int*, const int*, GdpRecMeta);

template <bool XV, bool SV, bool ANC>
static GdpRowsFn gdp_rs_pick(bool full, long U) {
    if (XV && SV && full && U == 3)
        return gdp_recurrent_rows_kernel<GDP_RS_L, GDP_RS_KPL, true, true, true, 3, ANC>;
    return full ? gdp_recurrent_rows_kernel<GDP_RS_L, GDP_RS_KPL, XV, SV, true, 0, ANC>
                : gdp_recurrent_rows_kernel<GDP_RS_L, GDP_RS_KPL, XV, SV, false, 0, ANC>;
}

template <bool ANC>
static GdpRowsFn gdp_rs_pick_any(bool xv, bool sv, bool full, long U) {
    return xv ? (sv ? gdp_rs_pick<true, true, ANC>(full, U) : gdp_rs_pick<true, false, ANC>(full, U))
              : (sv ? gdp_rs_pick<false, true, ANC>(full, U)
                    : gdp_rs_pick<false, false, ANC>(full, U));
}

static GdpReplayFn gdp_replay_pick(bool sv, bool full) {
    return sv ? (full ? gdp_anchor_replay_kernel<GDP_RS_L, GDP_RS_KPL, true, true>
                      : gdp_anchor_replay_kernel<GDP_RS_L, GDP_RS_KPL, true, false>)
              : (full ? gdp_anchor_replay_kernel<GDP_RS_L, GDP_RS_KPL, false, true>
                      : gdp_anchor_replay_kernel<GDP_RS_L, GDP_RS_KPL, false, false>);
}

/* ------------------------------------------------------------------ gdp_gated_norm */

struct GdpNormMeta {
    long x_row, x_head, x_dim;
    long z_row, z_col;
    long w_stride;
    long o_row, o_head, o_dim;
    int M, H, V, U;
    uint32_t xdt, zdt, wdt, odt;
    float eps;
};

__global__ void gdp_gated_norm_kernel(
    const void* __restrict__ x, const void* __restrict__ z,
    const void* __restrict__ w, void* __restrict__ o, GdpNormMeta m) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int lane = threadIdx.x & 31;
    GEN_DYN_LDS(float, sg);
    const long r = (long)m.U * t + (m.U - 1);
    const long xbase = r * m.x_row + (long)h * m.x_head;
    const long zbase = (long)t * m.z_row + (long)h * m.V * m.z_col;
    float ss = 0.0f;
    for (int d = lane; d < m.V; d += 32) {
        const float xv = gdp_ld(m.xdt, x, xbase + (long)d * m.x_dim);
        const float zv = gdp_ld(m.zdt, z, zbase + (long)d * m.z_col);
        const float sig = 1.0f / (1.0f + expf(-zv));
        const float gd = xv * (zv * sig);
        sg[d] = gd;
        ss += gd * gd;
    }
    ss = gen_wave_sum32(ss);
    const float inv = 1.0f / sqrtf(ss / (float)m.V + m.eps);
    const long obase = (long)t * m.o_row + (long)h * m.o_head;
    for (int d = lane; d < m.V; d += 32) {
        const float wv = gdp_ld(m.wdt, w, (long)(h * m.V + d) * m.w_stride);
        gdp_st(m.odt, o, obase + (long)d * m.o_dim, (sg[d] * inv) * wv);
    }
}

/* ------------------------------------------------------------------ host helpers */

static bool gdp_float_dt(uint32_t dt) {
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32;
}

struct GdpOut3 { long rs, hs, ds; };

static bool gdp_out3_meta(const RadTensor* t, long rows, long H, long W, GdpOut3* o) {
    if (!t || !t->data || t->rank == 0 || !gdp_float_dt(t->dtype)) return false;
    if (gen_numel(t) < rows * H * W) return false;
    if (t->rank == 3) {
        if (t->shape[0] != rows || t->shape[1] != H || t->shape[2] != W) return false;
        o->rs = t->stride[0];
        o->hs = t->stride[1];
        o->ds = t->stride[2];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[0] == rows && t->shape[1] == H * W) {
            o->rs = t->stride[0];
            o->hs = W * t->stride[1];
            o->ds = t->stride[1];
            return true;
        }
        if (t->shape[0] == rows * H && t->shape[1] == W) {
            o->rs = H * t->stride[0];
            o->hs = t->stride[0];
            o->ds = t->stride[1];
            return true;
        }
        return false;
    }
    if (t->rank == 1 && gen_contig(t)) {
        o->rs = H * W;
        o->hs = W;
        o->ds = 1;
        return true;
    }
    return false;
}

static bool gdp_out2_meta(const RadTensor* t, long rows, long H, long* rs, long* hs) {
    if (!t || !t->data || t->rank == 0 || t->dtype != RAD_F32) return false;
    if (gen_numel(t) < rows * H) return false;
    if (t->rank == 3) {
        if (t->shape[0] != rows || t->shape[1] != H || t->shape[2] != 1) return false;
        *rs = t->stride[0];
        *hs = t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[0] == rows && t->shape[1] == H) {
            *rs = t->stride[0];
            *hs = t->stride[1];
            return true;
        }
        if (t->shape[0] == rows * H && t->shape[1] == 1) {
            *rs = H * t->stride[0];
            *hs = t->stride[0];
            return true;
        }
        return false;
    }
    if (t->rank == 1 && gen_contig(t)) {
        *rs = H;
        *hs = 1;
        return true;
    }
    return false;
}

static bool gdp_vec_meta(const RadTensor* t, long n, uint32_t* dt, long* stride) {
    if (!t || !t->data || t->rank == 0 || gen_numel(t) < n) return false;
    if (t->rank == 1) *stride = t->stride[0];
    else if (t->rank == 2 && t->shape[0] == 1) *stride = t->stride[1];
    else if (gen_contig(t)) *stride = 1;
    else return false;
    *dt = t->dtype;
    return true;
}

static bool gdp_i32_vec_meta(const RadTensor* t, long n, long* stride) {
    if (!t || !t->data || t->dtype != RAD_I32 || t->rank == 0 || gen_numel(t) < n) return false;
    if (t->rank == 1) *stride = t->stride[0];
    else if (t->rank == 2 && t->shape[0] == 1) *stride = t->stride[1];
    else if (gen_contig(t)) *stride = 1;
    else return false;
    return true;
}

static void gdp_lower_bound(const RadArgs* a, bool* has, float* val) {
    const RadParam* p = (a && a->p) ? rad_param_find(a->p, a->n_p, "lower_bound") : nullptr;
    *has = p != nullptr;
    *val = p ? (float)gen_getf(a, "lower_bound", 0.0) : 0.0f;
}

static int gdp_i32_layout(const RadTensor* t, long n, int* mode, long* cols,
                          long* s0, long* s1) {
    if (!t || !t->data || t->dtype != RAD_I32 || t->rank < 1) return RAD_E_SHAPE;
    if (gen_numel(t) < n) return RAD_E_SHAPE;
    if (t->rank == 1) {
        *mode = 1;
        *cols = n;
        *s0 = t->stride[0];
        *s1 = 1;
        return RAD_OK;
    }
    if (t->rank == 2) {
        *mode = 2;
        *cols = t->shape[1];
        *s0 = t->stride[0];
        *s1 = t->stride[1];
        return RAD_OK;
    }
    if (gen_contig(t)) {
        *mode = 0;
        *cols = n;
        *s0 = 1;
        *s1 = 1;
        return RAD_OK;
    }
    return RAD_E_STRIDE;
}

}  /* namespace */

extern "C" int gen_rad_cu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* len = gen_opt(a, 0);
    const RadTensor* out = gen_opt(a, 1);
    if (!len || !out) return GEN_NO(RAD_E_INVAL);
    if (len->dtype != RAD_I32 || out->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    const long n = (long)gen_numel(out);
    if (n <= 0 || n > INT_MAX || gen_numel(len) < n) return GEN_NO(RAD_E_SHAPE);
    int lmode = 0, omode = 0;
    long lcols = 0, ls0 = 1, ls1 = 1, ocols = 0, os0 = 1, os1 = 1;
    int rc = gdp_i32_layout(len, n, &lmode, &lcols, &ls0, &ls1);
    if (rc != RAD_OK) return GEN_NO(rc);
    rc = gdp_i32_layout(out, n, &omode, &ocols, &os0, &os1);
    if (rc != RAD_OK) return GEN_NO(rc);
    const int mult = (int)gen_geti_or(a, "mult", 1);
    const unsigned grid = (unsigned)((n + 255) / 256);
    return GEN_EMIT(s, gdp_cu_mul_kernel, dim3(grid), dim3(256), 0,
                    (const int*)len->data, (int*)out->data, n, mult,
                    lmode, lcols, ls0, ls1, omode, ocols, os0, os1);
}

extern "C" int gen_rad_gdp_prep(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 11) return GEN_NO(RAD_E_INVAL);
    const RadTensor* x = gen_opt(a, 0);
    const RadTensor* av = gen_opt(a, 1);
    const RadTensor* bv = gen_opt(a, 2);
    const RadTensor* alog = gen_opt(a, 3);
    const RadTensor* dtb = gen_opt(a, 4);
    const RadTensor* cu = gen_opt(a, 5);
    const RadTensor* q = gen_opt(a, 6);
    const RadTensor* k = gen_opt(a, 7);
    const RadTensor* v = gen_opt(a, 8);
    const RadTensor* g = gen_opt(a, 9);
    const RadTensor* beta = gen_opt(a, 10);
    if (!x || !av || !bv || !alog || !dtb || !cu || !q || !k || !v || !g || !beta)
        return GEN_NO(RAD_E_INVAL);

    const long K = gen_geti_or(a, "head_k", 0), V = gen_geti_or(a, "head_v", 0);
    const long U = gen_geti_or(a, "num_householder", 0);
    const long chunk = gen_geti_or(a, "chunk", 0);
    if (K < 1 || V < 1 || U < 1 || chunk < 1) return GEN_NO(RAD_E_SHAPE);
    if (!gdp_float_dt(x->dtype) || !gdp_float_dt(av->dtype) || !gdp_float_dt(bv->dtype) ||
        !gdp_float_dt(q->dtype) || !gdp_float_dt(k->dtype) || !gdp_float_dt(v->dtype))
        return GEN_NO(RAD_E_DTYPE);
    if (alog->dtype != RAD_F32 || dtb->dtype != RAD_F32 || g->dtype != RAD_F32 ||
        beta->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    if (x->rank != 2 || !x->data || x->shape[0] < 1 || x->shape[1] < 1)
        return GEN_NO(RAD_E_SHAPE);
    const long M = (long)x->shape[0];
    if (M > INT_MAX) return GEN_NO(RAD_E_SHAPE);
    const long conv_dim = (long)x->shape[1];
    const long per_head = K + U * K + U * V;
    if (per_head <= 0 || conv_dim % per_head) return GEN_NO(RAD_E_SHAPE);
    const long H = conv_dim / per_head;
    if (H < 1 || H > INT_MAX) return GEN_NO(RAD_E_SHAPE);
    if (av->rank != 2 || !av->data || av->shape[0] != M || av->shape[1] != H)
        return GEN_NO(RAD_E_SHAPE);
    if (bv->rank != 2 || !bv->data || bv->shape[0] != M || bv->shape[1] != H * U)
        return GEN_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->dtype != RAD_I32 || !cu->data || cu->shape[0] < 2 ||
        cu->stride[0] < 1)
        return GEN_NO(RAD_E_SHAPE);

    uint32_t adt = 0, dtbd = 0;
    long alog_stride = 1, dtb_stride = 1;
    if (!gdp_vec_meta(alog, H, &adt, &alog_stride) || adt != RAD_F32)
        return GEN_NO(RAD_E_SHAPE);
    if (!gdp_vec_meta(dtb, H, &dtbd, &dtb_stride) || dtbd != RAD_F32)
        return GEN_NO(RAD_E_SHAPE);

    GdpOut3 qm{}, km{}, vm{};
    if (!gdp_out3_meta(q, U * M, H, K, &qm) || !gdp_out3_meta(k, U * M, H, K, &km) ||
        !gdp_out3_meta(v, U * M, H, V, &vm))
        return GEN_NO(RAD_E_SHAPE);
    long g_rs = 0, g_hs = 0, b_rs = 0, b_hs = 0;
    if (!gdp_out2_meta(g, U * M, H, &g_rs, &g_hs) ||
        !gdp_out2_meta(beta, U * M, H, &b_rs, &b_hs))
        return GEN_NO(RAD_E_SHAPE);

    const float l2_eps = (float)gen_getf(a, "l2_eps", 1e-6);
    const float sp_thr = (float)gen_getf(a, "softplus_thr", 20.0);
    bool has_lower = false;
    float lower = 0.0f;
    gdp_lower_bound(a, &has_lower, &lower);
    if (!std::isfinite(l2_eps) || l2_eps < 0 || !std::isfinite(sp_thr) ||
        (has_lower && !std::isfinite(lower)))
        return GEN_NO(RAD_E_INVAL);

    GdpPrepMeta m{};
    m.x_row = x->stride[0];
    m.x_col = x->stride[1];
    m.a_row = av->stride[0];
    m.a_col = av->stride[1];
    m.b_row = bv->stride[0];
    m.b_col = bv->stride[1];
    m.cu_stride = cu->stride[0];
    m.alog_stride = alog_stride;
    m.dtb_stride = dtb_stride;
    m.q_row = qm.rs;
    m.q_head = qm.hs;
    m.q_dim = qm.ds;
    m.k_row = km.rs;
    m.k_head = km.hs;
    m.k_dim = km.ds;
    m.v_row = vm.rs;
    m.v_head = vm.hs;
    m.v_dim = vm.ds;
    m.g_row = g_rs;
    m.g_head = g_hs;
    m.beta_row = b_rs;
    m.beta_head = b_hs;
    m.H = (int)H;
    m.K = (int)K;
    m.V = (int)V;
    m.U = (int)U;
    m.chunk = (int)chunk;
    m.M = (int)M;
    m.N = (int)(cu->shape[0] - 1);
    m.xdt = x->dtype;
    m.adt = av->dtype;
    m.bdt = bv->dtype;
    m.qdt = q->dtype;
    m.kdt = k->dtype;
    m.vdt = v->dtype;
    m.gdt = g->dtype;
    m.betadt = beta->dtype;
    m.l2_eps = l2_eps;
    m.sp_thr = sp_thr;
    m.lower = lower;
    m.has_lower = has_lower ? 1 : 0;

    const long total = M * H;
    int rc;
    /* The wave form: bf16 x/q/k/v, unit column strides, head_k a multiple of 4 up to 256 (8-byte
     * accesses), head_v even (4-byte pairs), at most 4 householders, and every base and pitch at
     * the access size. Anything else is the generic thread-a-(token, head) kernel. */
    const bool wave = x->dtype == RAD_BF16 && q->dtype == RAD_BF16 && k->dtype == RAD_BF16 &&
                      v->dtype == RAD_BF16 && m.x_col == 1 && m.q_dim == 1 && m.k_dim == 1 &&
                      m.v_dim == 1 && K % 4 == 0 && K <= 256 && V % 2 == 0 && U <= 4 &&
                      m.x_row % 4 == 0 && m.q_row % 4 == 0 && m.q_head % 4 == 0 &&
                      m.k_row % 4 == 0 && m.k_head % 4 == 0 && m.v_row % 2 == 0 &&
                      m.v_head % 2 == 0 && gen_aligned(gen_p(x), 8) && gen_aligned(gen_p(q), 8) &&
                      gen_aligned(gen_p(k), 8) && gen_aligned(gen_p(v), 4) && V <= 64;
    if (wave) {
        /* Eight waves a block, a wave a (token, head); g's cumsum is folded in: one launch. */
        const unsigned grid = (unsigned)((total + 7) / 8);
        if (K <= 128)
            return GEN_EMIT(s, gdp_prep_tokens_bf16_kernel<1>, dim3(grid), dim3(256), 0,
                            (const uint16_t*)gen_p(x), gen_p(av), gen_p(bv), gen_p(alog),
                            gen_p(dtb), (const int*)gen_p(cu), (uint16_t*)gen_wp(q),
                            (uint16_t*)gen_wp(k), (uint16_t*)gen_wp(v), (float*)gen_wp(g),
                            (float*)gen_wp(beta), m);
        return GEN_EMIT(s, gdp_prep_tokens_bf16_kernel<2>, dim3(grid), dim3(256), 0,
                        (const uint16_t*)gen_p(x), gen_p(av), gen_p(bv), gen_p(alog),
                        gen_p(dtb), (const int*)gen_p(cu), (uint16_t*)gen_wp(q),
                        (uint16_t*)gen_wp(k), (uint16_t*)gen_wp(v), (float*)gen_wp(g),
                        (float*)gen_wp(beta), m);
    }
    const unsigned grid = (unsigned)((total + 255) / 256);
    rc = GEN_EMIT(s, gdp_prep_tokens_kernel, dim3(grid), dim3(256), 0,
                  gen_p(x), gen_p(av), gen_p(bv), gen_p(alog), gen_p(dtb),
                  (const int*)gen_p(cu), gen_wp(q), gen_wp(k), gen_wp(v),
                  (float*)gen_wp(g), (float*)gen_wp(beta), m);
    if (rc != RAD_OK) return rc;
    const long total2 = U * M * H;
    const unsigned grid2 = (unsigned)((total2 + 255) / 256);
    return GEN_EMIT(s, gdp_prep_cumsum_chunks_kernel, dim3(grid2), dim3(256), 0,
                    (float*)gen_wp(g), (const int*)gen_p(cu), m);
}

extern "C" int gen_rad_gdp_recurrent_update(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 10) return GEN_NO(RAD_E_INVAL);
    const RadTensor* x = gen_opt(a, 0);
    const RadTensor* av = gen_opt(a, 1);
    const RadTensor* bv = gen_opt(a, 2);
    const RadTensor* alog = gen_opt(a, 3);
    const RadTensor* dtb = gen_opt(a, 4);
    const RadTensor* state = gen_opt(a, 5);
    const RadTensor* sidx = gen_opt(a, 6);
    const RadTensor* nacc = gen_opt(a, 7);
    const RadTensor* cu = gen_opt(a, 8);
    const RadTensor* o = gen_opt(a, 9);
    if (!x || !av || !bv || !alog || !dtb || !state || !sidx || !cu || !o)
        return GEN_NO(RAD_E_INVAL);

    const long K = gen_geti_or(a, "head_k", 0), V = gen_geti_or(a, "head_v", 0);
    const long U = gen_geti_or(a, "num_householder", 0);
    if (K < 1 || V < 1 || U < 1) return GEN_NO(RAD_E_SHAPE);
    /* state_form: per_candidate (absent) or anchor (rad_gdp_anchor.h). */
    bool anchor = false;
    if (const char* sf = gen_gets(a, "state_form")) {
        anchor = strcmp(sf, "anchor") == 0;
        if (!anchor && strcmp(sf, "per_candidate") != 0) return GEN_NO(RAD_E_UNSUPPORTED);
    }
    const long rec = rad_gdp_anchor_rec(K, V, U), tmax = rad_gdp_anchor_tmax(K, V, U);
    if (anchor && tmax < 1) return GEN_NO(RAD_E_SHAPE);
    if (V > 1024 || (long)V * K * (long)sizeof(float) > 65536) return GEN_NO(RAD_E_SHAPE);
    if (!gdp_float_dt(x->dtype) || !gdp_float_dt(av->dtype) || !gdp_float_dt(bv->dtype) ||
        !gdp_float_dt(o->dtype))
        return GEN_NO(RAD_E_DTYPE);
    if (alog->dtype != RAD_F32 || dtb->dtype != RAD_F32 || state->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    if (x->rank != 2 || !x->data || x->shape[0] < 1 || x->shape[1] < 1)
        return GEN_NO(RAD_E_SHAPE);
    const long M = (long)x->shape[0];
    if (M > INT_MAX) return GEN_NO(RAD_E_SHAPE);
    const long conv_dim = (long)x->shape[1];
    const long per_head = K + U * K + U * V;
    if (per_head <= 0 || conv_dim % per_head) return GEN_NO(RAD_E_SHAPE);
    const long H = conv_dim / per_head;
    if (H < 1 || H > 65535) return GEN_NO(RAD_E_SHAPE);
    if (av->rank != 2 || !av->data || av->shape[0] != M || av->shape[1] != H)
        return GEN_NO(RAD_E_SHAPE);
    if (bv->rank != 2 || !bv->data || bv->shape[0] != M || bv->shape[1] != H * U)
        return GEN_NO(RAD_E_SHAPE);

    uint32_t adt = 0, dtbd = 0;
    long alog_stride = 1, dtb_stride = 1;
    if (!gdp_vec_meta(alog, H, &adt, &alog_stride) || adt != RAD_F32)
        return GEN_NO(RAD_E_SHAPE);
    if (!gdp_vec_meta(dtb, H, &dtbd, &dtb_stride) || dtbd != RAD_F32)
        return GEN_NO(RAD_E_SHAPE);

    if (state->rank != 4 || !state->data || state->shape[0] < 1 ||
        state->shape[0] > INT_MAX || state->shape[1] != H || state->shape[2] != V ||
        state->shape[3] != K)
        return GEN_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->dtype != RAD_I32 || !cu->data || cu->shape[0] < 2 ||
        cu->stride[0] < 1 || cu->shape[0] - 1 > 65535)
        return GEN_NO(RAD_E_SHAPE);
    const long N = (long)cu->shape[0] - 1;
    if (sidx->rank != 2 || sidx->dtype != RAD_I32 || !sidx->data || sidx->shape[0] < N ||
        sidx->shape[1] < 1 || sidx->shape[1] > INT_MAX)
        return GEN_NO(RAD_E_SHAPE);
    const long width = (long)sidx->shape[1];
    if (anchor && width < RAD_GDP_RECORD_COL + 1) return GEN_NO(RAD_E_SHAPE);
    /* The anchor reads a head's record block as dense [V, K] rows. */
    if (anchor && (state->stride[3] != 1 || state->stride[2] != K)) return GEN_NO(RAD_E_STRIDE);
    long nacc_stride = 1;
    if (nacc && !gdp_i32_vec_meta(nacc, N, &nacc_stride)) return GEN_NO(RAD_E_SHAPE);

    GdpOut3 om{};
    if (!gdp_out3_meta(o, M, H, V, &om)) return GEN_NO(RAD_E_SHAPE);

    const float scale = (float)gen_getf(a, "scale", 1.0);
    const float l2_eps = (float)gen_getf(a, "l2_eps", 1e-6);
    const float sp_thr = (float)gen_getf(a, "softplus_thr", 20.0);
    bool has_lower = false;
    float lower = 0.0f;
    gdp_lower_bound(a, &has_lower, &lower);
    if (!std::isfinite(scale) || !std::isfinite(l2_eps) || l2_eps < 0 ||
        !std::isfinite(sp_thr) || (has_lower && !std::isfinite(lower)))
        return GEN_NO(RAD_E_INVAL);

    GdpRecMeta m{};
    m.x_row = x->stride[0];
    m.x_col = x->stride[1];
    m.a_row = av->stride[0];
    m.a_col = av->stride[1];
    m.b_row = bv->stride[0];
    m.b_col = bv->stride[1];
    m.alog_stride = alog_stride;
    m.dtb_stride = dtb_stride;
    m.ss0 = state->stride[0];
    m.ss1 = state->stride[1];
    m.ss2 = state->stride[2];
    m.ss3 = state->stride[3];
    m.is0 = sidx->stride[0];
    m.is1 = sidx->stride[1];
    m.nacc_stride = nacc_stride;
    m.cu_stride = cu->stride[0];
    m.o_row = om.rs;
    m.o_head = om.hs;
    m.o_dim = om.ds;
    m.H = (int)H;
    m.K = (int)K;
    m.V = (int)V;
    m.U = (int)U;
    m.M = (int)M;
    m.N = (int)N;
    m.slots = (int)state->shape[0];
    m.width = (int)width;
    m.xdt = x->dtype;
    m.adt = av->dtype;
    m.bdt = bv->dtype;
    m.odt = o->dtype;
    m.scale = scale;
    m.l2_eps = l2_eps;
    m.sp_thr = sp_thr;
    m.lower = lower;
    m.has_lower = has_lower ? 1 : 0;
    m.anchor = anchor ? 1 : 0;
    m.tmax = (int)tmax;
    m.rec = rec;

    if (K <= GDP_RS_L * GDP_RS_KPL && U <= GDP_RS_UMAX) {
        /* Row-split fast path: GDP_RS_THREADS / GDP_RS_L state rows of one head a block. */
        const bool xv = x->dtype == RAD_BF16 && av->dtype == RAD_BF16 &&
                        bv->dtype == RAD_BF16 && o->dtype == RAD_BF16 && m.x_col == 1 &&
                        m.x_row % 4 == 0 && K % 4 == 0 && ((uintptr_t)x->data & 7) == 0;
        const bool sv = m.ss3 == 1 && m.ss0 % 4 == 0 && m.ss1 % 4 == 0 && m.ss2 % 4 == 0 &&
                        K % 4 == 0 && ((uintptr_t)state->data & 15) == 0;
        const bool full = K == GDP_RS_L * GDP_RS_KPL;
        const GdpRowsFn fn = anchor ? gdp_rs_pick_any<true>(xv, sv, full, U)
                                    : gdp_rs_pick_any<false>(xv, sv, full, U);
        const long rb = GDP_RS_THREADS / GDP_RS_L;
        if (anchor) {
            const int rc = GEN_EMIT(s, gdp_replay_pick(sv, full),
                                    dim3((unsigned)((V + rb - 1) / rb), (unsigned)H, (unsigned)N),
                                    dim3(GDP_RS_THREADS), 0,
                                    (float*)gen_wp(state), (const int*)gen_p(sidx),
                                    nacc ? (const int*)gen_p(nacc) : nullptr,
                                    (const int*)gen_p(cu), m);
            if (rc != RAD_OK) return rc;
        }
        return GEN_EMIT(s, fn, dim3((unsigned)((V + rb - 1) / rb), (unsigned)H, (unsigned)N),
                        dim3(GDP_RS_THREADS), 0,
                        gen_p(x), gen_p(av), gen_p(bv), gen_p(alog), gen_p(dtb),
                        (float*)gen_wp(state), (const int*)gen_p(sidx),
                        nacc ? (const int*)gen_p(nacc) : nullptr, (const int*)gen_p(cu),
                        gen_wp(o), m);
    }

    const unsigned shared = (unsigned)((long)V * K * (long)sizeof(float));
    return GEN_EMIT(s, gdp_recurrent_update_kernel, dim3((unsigned)N, (unsigned)H),
                    dim3((unsigned)V), shared,
                    gen_p(x), gen_p(av), gen_p(bv), gen_p(alog), gen_p(dtb),
                    (float*)gen_wp(state), (const int*)gen_p(sidx),
                    nacc ? (const int*)gen_p(nacc) : nullptr, (const int*)gen_p(cu),
                    gen_wp(o), m);
}

extern "C" int gen_rad_gdp_gated_norm(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return GEN_NO(RAD_E_INVAL);
    const RadTensor* x = gen_opt(a, 0);
    const RadTensor* z = gen_opt(a, 1);
    const RadTensor* w = gen_opt(a, 2);
    const RadTensor* o = gen_opt(a, 3);
    if (!x || !z || !w || !o) return GEN_NO(RAD_E_INVAL);
    const long H = gen_geti_or(a, "heads", 0), V = gen_geti_or(a, "head_v", 0);
    const long U = gen_geti_or(a, "num_householder", 0);
    if (H < 1 || V < 1 || U < 1 || H > 65535) return GEN_NO(RAD_E_SHAPE);
    if ((long)V * (long)sizeof(float) > 65536) return GEN_NO(RAD_E_SHAPE);
    if (!gdp_float_dt(x->dtype) || !gdp_float_dt(z->dtype) || !gdp_float_dt(w->dtype) ||
        !gdp_float_dt(o->dtype))
        return GEN_NO(RAD_E_DTYPE);

    long M = 0;
    if (o->rank == 3) {
        if (o->shape[1] != H || o->shape[2] != V) return GEN_NO(RAD_E_SHAPE);
        M = (long)o->shape[0];
    } else if (o->rank == 2) {
        if (o->shape[1] == H * V) M = (long)o->shape[0];
        else if (o->shape[1] == V && o->shape[0] % H == 0) M = (long)o->shape[0] / H;
        else return GEN_NO(RAD_E_SHAPE);
    } else if (o->rank == 1) {
        if (gen_numel(o) % (H * V)) return GEN_NO(RAD_E_SHAPE);
        M = (long)gen_numel(o) / (H * V);
    } else return GEN_NO(RAD_E_SHAPE);
    if (M < 1 || M > 65535) return GEN_NO(RAD_E_SHAPE);

    GdpOut3 xm{}, om{};
    if (!gdp_out3_meta(x, U * M, H, V, &xm)) return GEN_NO(RAD_E_SHAPE);
    if (!gdp_out3_meta(o, M, H, V, &om)) return GEN_NO(RAD_E_SHAPE);
    if (z->rank != 2 || !z->data || z->shape[0] < M || z->shape[1] < H * V)
        return GEN_NO(RAD_E_SHAPE);

    uint32_t wdt = 0;
    long w_stride = 1;
    if (!gdp_vec_meta(w, H * V, &wdt, &w_stride)) return GEN_NO(RAD_E_SHAPE);
    const float eps = (float)gen_getf(a, "eps", 1e-5);
    if (!std::isfinite(eps) || eps < 0) return GEN_NO(RAD_E_INVAL);

    GdpNormMeta m{};
    m.x_row = xm.rs;
    m.x_head = xm.hs;
    m.x_dim = xm.ds;
    m.z_row = z->stride[0];
    m.z_col = z->stride[1];
    m.w_stride = w_stride;
    m.o_row = om.rs;
    m.o_head = om.hs;
    m.o_dim = om.ds;
    m.M = (int)M;
    m.H = (int)H;
    m.V = (int)V;
    m.U = (int)U;
    m.xdt = x->dtype;
    m.zdt = z->dtype;
    m.wdt = wdt;
    m.odt = o->dtype;
    m.eps = eps;

    const unsigned shared = (unsigned)(V * (long)sizeof(float));
    return GEN_EMIT(s, gdp_gated_norm_kernel, dim3((unsigned)M, (unsigned)H), dim3(32),
                    shared, gen_p(x), gen_p(z), gen_p(w), gen_wp(o), m);
}
