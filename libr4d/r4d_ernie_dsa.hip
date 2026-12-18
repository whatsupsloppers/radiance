/* r4d_ernie_dsa.hip -- ERNIE-5.5 D-layer token-level Lightning Indexer & sparse Absorbed MLA:
 *   - r4d_rad_dsa_index_store: scatter token-level FP8 keys + F32 scales into paged U8 KV cache
 *   - r4d_rad_dsa_token_score: 1..64-head FP8 WMMA scoring over causal remote tokens (heads padded
 *     to a multiple of 16 with zero queries and gates: NemoChonk's indexer has 4)
 *   - r4d_rad_dsa_token_select: deterministic 4-pass radix top-k union local window -> slots
 *   - r4d_rad_mla_attn_sparse (+ scratch): sparse latent MQA over physical slots + optional rope/sink
 *     (a prefill chunk at 64 heads: the WMMA form of r4d_latent_mqa_wmma.h)
 */
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_plugin.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_latent_mqa_wmma.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

static inline bool is_bf16(const RadTensor* t)   { return t && t->dtype == (uint32_t)RAD_BF16; }
static inline bool is_f32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_F32; }
static inline bool is_i32(const RadTensor* t)    { return t && t->dtype == (uint32_t)RAD_I32; }
static inline bool is_u8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_U8; }
static inline bool is_f8e4m3(const RadTensor* t) { return t && t->dtype == (uint32_t)RAD_F8E4M3; }
static inline bool is_i8(const RadTensor* t)     { return t && t->dtype == (uint32_t)RAD_I8; }

static bool parse_head_mat_bf16(const RadTensor* t, long rows, long heads, long dim,
                                long* rs, long* hs) {
    if (!is_bf16(t) || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = (long)t->stride[0];
        *hs = (long)t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = (long)t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/* ====================================================================== dsa_index_store */

__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst    = cache + page * cp + off * ct;
    const uint32_t w = bytes4(k + (long)m * kp + lane * 4);
    *(uint32_t*)(dst + lane * 4) = w;
    if (lane == 0) *(float*)(dst + 128) = ks[(long)m * ksp];
}

/* ====================================================================== dsa_token_score */

struct TokenScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0;
    float norm;
    int  h;       /* live heads; HEADS - h padding heads score zero */
    int  kiter;   /* key tiles a block */
};

__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(const int32_t* __restrict__ cu,
                                                            int32_t* __restrict__ out,
                                                            long cs, long os, int n, int row0) {
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
}

/* A block takes `kiter` consecutive tiles of 16 * TILES keys of one row (1 at decode, so a short
 * row still spreads over the device); the row's queries are staged once. Each key's score is
 * computed exactly as with one tile a block. */
template <int HEADS, int TILES>
__global__ __launch_bounds__(HEADS * 2) void dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m) {
    constexpr int kWaves     = HEADS / 16;
    constexpr int kThreads   = kWaves * 32;
    constexpr int kScoreKeys = 16 * TILES;

    __shared__ __align__(16) uint8_t qa[HEADS * 136];
    __shared__ __align__(16) uint8_t kb[kScoreKeys * 136];
    __shared__ int   sh_seq, sh_rem, pages[kScoreKeys];
    __shared__ float scales[kScoreKeys], coeffs[HEADS], partial[kWaves][kScoreKeys];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int r    = (int)blockIdx.y;
    const int tb   = (int)blockIdx.x * m.kiter * kScoreKeys;

    if (tid == 0) {
        int s = -1;
        const int sr = m.row0 + r;
        for (int i = 0; i < m.seqs; ++i) {
            if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    const int tend = min(m.cols, tb + m.kiter * kScoreKeys);
    if (tb >= rem) {
        for (int i = tb + tid; i < tend; i += kThreads) out[(long)r * m.op + i] = -INFINITY;
        return;
    }

    /* A padding head (h >= m.h) has a zero query and a zero coefficient: relu(0) * 0 adds an
     * exact zero to every key's sum. */
    if (tid < HEADS)
        coeffs[tid] = tid < m.h ? qs[(long)r * m.qsr + (long)tid * m.qsc] *
                                      gate[(long)r * m.gr + (long)tid * m.gc]
                                : 0.0f;

    for (int j = tid; j < HEADS * 32; j += kThreads) {
        const int h = j >> 5;
        const int d = (j & 31) * 4;
        *(uint32_t*)(qa + h * 136 + d) =
            h < m.h ? bytes4(q + (long)r * m.qr + (long)h * m.qh + d) : 0u;
    }

    for (int t0 = tb; t0 < tend; t0 += kScoreKeys) {
        if (t0 >= rem) {
            for (int i = t0 + tid; i < tend; i += kThreads) out[(long)r * m.op + i] = -INFINITY;
            break;
        }
        if (t0 != tb) __syncthreads();               /* the previous tile is consumed */
        for (int i = tid; i < kScoreKeys; i += kThreads) {
            const int tok = t0 + i;
            int p = (seq >= 0 && tok < rem && tok < m.cols)
                ? bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc]
                : -1;
            if (p < 0 || p >= m.pages) p = -1;
            pages[i]  = p;
            scales[i] = (p >= 0)
                ? *(const float*)(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + 128)
                : 0.0f;
        }
        __syncthreads();

        for (int j = tid; j < kScoreKeys * 32; j += kThreads) {
            const int b = j >> 5;
            const int d = (j & 31) * 4;
            const int p = pages[b];
            const int tok = t0 + b;
            *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                ? bytes4(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + d)
                : 0u;
        }
        __syncthreads();

        r4d_fp8::f8v acc[TILES];
#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) acc[tile] = r4d_fp8::acc_zero();

#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const auto a = r4d_fp8::frag<128>(qa, wave * 16, d, lane);
#pragma unroll
            for (int tile = 0; tile < TILES; ++tile)
                acc[tile] = r4d_fp8::mma(a, r4d_fp8::frag<128>(kb, tile * 16, d, lane), acc[tile]);
        }

#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) {
            float val = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                val += fmaxf(acc[tile][j], 0.0f) * coeffs[wave * 16 + (lane >> 4) * 8 + j];
            val += __shfl_xor(val, 16, 32);
            if (lane < 16) partial[wave][tile * 16 + lane] = val;
        }
        __syncthreads();

        for (int i = tid; i < kScoreKeys; i += kThreads) {
            if (t0 + i < m.cols) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kWaves; ++w) total += partial[w][i];
                out[(long)r * m.op + t0 + i] =
                    (pages[i] >= 0) ? total * scales[i] * m.norm : -INFINITY;
            }
        }
    }
}

/* ====================================================================== dsa_token_score, 4 heads */

/* The NemoChonk indexer rows below (4-head score, context-scaling select) come from hazyumps'
 * parallel NemoChonk port, upstream PR #1394 (commits 77397c27, bbf93b22). */
/* NemoChonk's indexer has 4 heads, so a 16-row WMMA tile holds 4 query rows x 4 heads (tile row
 * 4r + h). The padded kernel above spends 12 of 16 rows on zero queries. Here a block takes RG
 * tiles and stages each 64-key tile once for all of them, so the key bytes read per scored
 * (row, key) fall by the tile count. Each lane sums its four heads in the padded kernel's order
 * (h = 0..3, then the zero pads), so the scores are that kernel's bit for bit. Rows share a key
 * tile only in a one-sequence batch (m.seqs == 1); otherwise a block is one row. */
constexpr int kP4Threads = 128;  /* four waves; a wave scores 16 of a tile's 64 keys */
constexpr int kP4Keys    = 64;
constexpr int kP4Iter    = 16;   /* most key tiles a block walks, so its queries are staged once */

template <int RG>
__global__ __launch_bounds__(kP4Threads) void dsa_token_score4_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, TokenScoreMeta m, int rpt,
    int kiter) {
    constexpr int kSlots = RG * 16;  /* WMMA rows of the block: tile * 16 + 4 * row + head */

    __shared__ __align__(16) uint8_t qa[kSlots * 136];
    __shared__ __align__(16) uint8_t kb[kP4Keys * 136];
    __shared__ int   sh_seq[RG * 4], sh_rem[RG * 4];
    __shared__ int   seq_k, rem_k;
    __shared__ int   pages[kP4Keys];
    __shared__ float scales[kP4Keys], coeffs[kSlots];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int nr   = RG * rpt;                              /* rows of the block */
    const int lr0  = (int)blockIdx.y * nr;                  /* its first row, local */
    const int tb   = (int)blockIdx.x * kiter * kP4Keys;
    const int tend = min(m.cols, tb + kiter * kP4Keys);

    if (tid < nr) {
        const int lr = lr0 + tid, sr = m.row0 + lr;
        int s = -1;
        if (lr < m.rows)
            for (int i = 0; i < m.seqs; ++i)
                if (sr >= cu[(long)i * m.cur] && sr < cu[(long)(i + 1) * m.cur]) {
                    s = i;
                    break;
                }
        const int p = (s >= 0) ? pos[(long)sr * m.pos_s] : -1;
        sh_seq[tid] = (s >= 0 && p >= 0) ? s : -1;
        sh_rem[tid] = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int sq = -1, rm = 0;
        for (int k = 0; k < nr; ++k) {
            sq = max(sq, sh_seq[k]);
            rm = max(rm, sh_rem[k]);
        }
        seq_k = sq;
        rem_k = rm;
    }
    __syncthreads();

    const int seq = seq_k, rem = rem_k;
    if (seq < 0 || rem <= 0 || tb >= rem) {
        for (int i = tb + tid; i < tend; i += kP4Threads)
            for (int k = 0; k < nr; ++k)
                if (lr0 + k < m.rows) out[(long)(lr0 + k) * m.op + i] = -INFINITY;
        return;
    }

    /* A slot is live when its row is in the block, the row is causal here, and it is a head. */
    for (int s = tid; s < kSlots; s += kP4Threads) {
        const int tile = s >> 4, rr = (s & 15) >> 2, h = s & 3;
        const int k    = tile * rpt + rr;
        const bool ok = rr < rpt && k < nr && lr0 + k < m.rows && sh_seq[k] >= 0;
        coeffs[s] = ok ? qs[(long)(lr0 + k) * m.qsr + (long)h * m.qsc] *
                             gate[(long)(lr0 + k) * m.gr + (long)h * m.gc]
                       : 0.0f;
    }
    for (int j = tid; j < kSlots * 32; j += kP4Threads) {
        const int s = j >> 5, d = (j & 31) * 4;
        const int tile = s >> 4, rr = (s & 15) >> 2, h = s & 3;
        const int k    = tile * rpt + rr;
        const bool ok = rr < rpt && k < nr && lr0 + k < m.rows && sh_seq[k] >= 0;
        *(uint32_t*)(qa + s * 136 + d) =
            ok ? bytes4(q + (long)(lr0 + k) * m.qr + (long)h * m.qh + d) : 0u;
    }

    for (int t0 = tb; t0 < tend; t0 += kP4Keys) {
        if (t0 >= rem) {
            for (int i = t0 + tid; i < tend; i += kP4Threads)
                for (int k = 0; k < nr; ++k)
                    if (lr0 + k < m.rows) out[(long)(lr0 + k) * m.op + i] = -INFINITY;
            break;
        }
        if (t0 != tb) __syncthreads();   /* the previous tile is consumed */
        for (int i = tid; i < kP4Keys; i += kP4Threads) {
            const int tok = t0 + i;
            int p = (tok < rem && tok < m.cols)
                ? bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc]
                : -1;
            if (p < 0 || p >= m.pages) p = -1;
            pages[i]  = p;
            scales[i] = (p >= 0)
                ? *(const float*)(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + 128)
                : 0.0f;
        }
        __syncthreads();
        for (int j = tid; j < kP4Keys * 32; j += kP4Threads) {
            const int b = j >> 5, d = (j & 31) * 4;
            const int p = pages[b];
            const int tok = t0 + b;
            *(uint32_t*)(kb + b * 136 + d) = (p >= 0)
                ? bytes4(cache + (long)p * m.kp + (long)(tok % m.bs) * m.kt + d)
                : 0u;
        }
        __syncthreads();

        r4d_fp8::f8v acc[RG];
#pragma unroll
        for (int tile = 0; tile < RG; ++tile) acc[tile] = r4d_fp8::acc_zero();
#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const auto b = r4d_fp8::frag<128>(kb, wave * 16, d, lane);
#pragma unroll
            for (int tile = 0; tile < RG; ++tile)
                acc[tile] = r4d_fp8::mma(r4d_fp8::frag<128>(qa, tile * 16, d, lane), b, acc[tile]);
        }

        /* Lane (g, col) holds rows 8g..8g+7 of each tile, i.e. query rows 2g and 2g+1, for key
         * wave * 16 + col. Each query row sums its four heads in order, as the padded kernel does. */
        const int g = lane >> 4, col = lane & 15;
        const int i = wave * 16 + col, tok = t0 + i;
        const int p = pages[i];
        const float sc = scales[i];
#pragma unroll
        for (int tile = 0; tile < RG; ++tile)
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int rr = 2 * g + s, k = tile * rpt + rr;
                if (rr >= rpt || k >= nr || lr0 + k >= m.rows || tok >= m.cols) continue;
                float val = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int j = s * 4 + h;
                    val += fmaxf(acc[tile][j], 0.0f) * coeffs[tile * 16 + g * 8 + j];
                }
                out[(long)(lr0 + k) * m.op + tok] =
                    (p >= 0 && tok < sh_rem[k]) ? val * sc * m.norm : -INFINITY;
            }
    }
}

/* ====================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;
constexpr int kSelMaxM    = 64;

static inline int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = r4d_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = r4d_wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = t; b < rem_end; b += kSelThreads) {
                const uint32_t k = cached ? sh_key[b] : key_at(b);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    __syncthreads();
    if (t == 0) sh_out = 0;
    __syncthreads();

    uint32_t taken_eq = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
        const int b = b0 + t;
        uint32_t k = 0;
        if (b < rem_end) k = cached ? sh_key[b] : key_at(b);
        const bool hi = (k != 0u) && (rem_end <= topk || k > T);
        const bool eq = (k != 0u) && (rem_end > topk) && (k == T);

        const unsigned long long mh = __ballot(hi), me = __ballot(eq);
        const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t before_h = 0, tot_h = 0;
        sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
        const uint32_t base_h = sh_out + before_h;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t before_e = 0, tot_e = 0;
        sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
        const uint32_t base_e = taken_eq + before_e;

        if (hi) {
            const uint32_t sl_idx = base_h + rh;
            if (sl_idx < (uint32_t)topk) ou[sl_idx] = slot_at(b);
        }
        if (eq) {
            const uint32_t rnk = base_e + re;
            if (rnk < need) {
                const uint32_t sl_idx = (uint32_t)topk - need + rnk;
                ou[sl_idx] = slot_at(b);
            }
        }
        __syncthreads();
        if (t == 0) sh_out += tot_h;
        taken_eq += tot_e;
        __syncthreads();
    }

    if (t == 0) {
        if (rem_end > topk && T != 0u) sh_out = (uint32_t)topk;
    }
    __syncthreads();

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

/* ====================================================================== dsa_token_select, batched */

/* The selection of dsa_token_select_kernel, slot for slot: the same keys, the same four radix
 * passes, a tie at the threshold keeps the lower token, and the slots are the hi tokens ascending,
 * then the tie tokens ascending, then the window. The difference is in the walks over the keys: a
 * thread takes kSel2U keys per step with all their loads in flight, and the compaction scans a
 * batch of kSel2U * 256 keys with two barriers instead of about five per 256. */
constexpr int kSel2U = 16;

__global__ __launch_bounds__(kSelThreads) void dsa_token_select_batched_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t cnt_h[kSel2U * kSelWaves], cnt_e[kSel2U * kSelWaves];
    __shared__ uint32_t sh_T, sh_need;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b0 = t; b0 < rem_end; b0 += kSelThreads * kSel2U) {
                uint32_t kk[kSel2U];
#pragma unroll
                for (int u = 0; u < kSel2U; ++u) {
                    const int b = b0 + u * kSelThreads;
                    kk[u] = (b < rem_end) ? (cached ? sh_key[b] : key_at(b)) : 0u;
                }
#pragma unroll
                for (int u = 0; u < kSel2U; ++u)
                    if (kk[u] != 0u && (kk[u] & mask) == (fixed & mask))
                        atomicAdd(&hist[(kk[u] >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    /* Batches of kSel2U * 256 keys in token order. Within a batch the position of an item is the
     * count before its (step, wave) pair plus its lanes below, so the order stays token order. */
    uint32_t n_h = 0, n_e = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads * kSel2U) {
        uint32_t kk[kSel2U];
#pragma unroll
        for (int u = 0; u < kSel2U; ++u) {
            const int b = b0 + u * kSelThreads + t;
            kk[u] = (b < rem_end) ? (cached ? sh_key[b] : key_at(b)) : 0u;
        }
        unsigned long long mh[kSel2U], me[kSel2U];
#pragma unroll
        for (int u = 0; u < kSel2U; ++u) {
            const bool hi = (kk[u] != 0u) && (rem_end <= topk || kk[u] > T);
            const bool eq = (kk[u] != 0u) && (rem_end > topk) && (kk[u] == T);
            mh[u] = __ballot(hi);
            me[u] = __ballot(eq);
            if (lane == 0) {
                cnt_h[u * kSelWaves + wave] = (uint32_t)__popcll(mh[u]);
                cnt_e[u * kSelWaves + wave] = (uint32_t)__popcll(me[u]);
            }
        }
        __syncthreads();
        uint32_t run_h = n_h, run_e = n_e;
#pragma unroll
        for (int u = 0; u < kSel2U; ++u) {
            uint32_t off_h = 0, off_e = 0, tot_h = 0, tot_e = 0;
            for (int w = 0; w < kSelWaves; ++w) {
                const uint32_t ch = cnt_h[u * kSelWaves + w], ce = cnt_e[u * kSelWaves + w];
                if (w < wave) { off_h += ch; off_e += ce; }
                tot_h += ch;
                tot_e += ce;
            }
            const unsigned long long below = (1ull << lane) - 1ull;
            const uint32_t rh = off_h + (uint32_t)__popcll(mh[u] & below);
            const uint32_t re = off_e + (uint32_t)__popcll(me[u] & below);
            const int b = b0 + u * kSelThreads + t;
            const bool hi = (kk[u] != 0u) && (rem_end <= topk || kk[u] > T);
            const bool eq = (kk[u] != 0u) && (rem_end > topk) && (kk[u] == T);
            if (hi && run_h + rh < (uint32_t)topk) ou[run_h + rh] = slot_at(b);
            if (eq && run_e + re < need)
                ou[(uint32_t)topk - need + run_e + re] = slot_at(b);
            run_h += tot_h;
            run_e += tot_e;
        }
        n_h = run_h;
        n_e = run_e;
        __syncthreads();
    }

    if (t == 0) sh_T = n_h;
    __syncthreads();
    uint32_t hi_out = sh_T;
    if (t == 0) {
        if (rem_end > topk && T != 0u) hi_out = (uint32_t)topk;
        sh_T = hi_out;
    }
    __syncthreads();
    const uint32_t sh_out0 = sh_T;

    /* The window: as dsa_token_select_kernel, appended after the selected slots. */
    uint32_t wbase = sh_out0;
    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        if (valid) ou[wbase + before_v + rv] = sl;
        __syncthreads();
        wbase += tot_v;
    }

    const uint32_t total_out = wbase;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

/* ====================================================================== mla_attn_sparse */

constexpr int kMlaD            = 512;
constexpr int kMlaRD           = 64;
constexpr int kMlaPart         = kMlaD + 2;
constexpr int kMlaSplitMaxRows = 32;

static inline int mla_sparse_splits(long heads) {
    return (int)std::min(16l, (256 + heads - 1) / heads);
}

struct MlaSparseMeta {
    const uint16_t* q;
    const uint16_t* q_rope;
    const void*     kv;
    const int32_t*  slots;
    const int32_t*  len;
    const void*     sinks;
    void*           scratch;
    uint16_t*       out;
    int  rows, heads, bs, max_sel, splits;
    long max_slots;
    long q_r, q_h, qr_r, qr_h, o_r, o_h, kv_p, kv_t, sl_r, sl_c, ln_s, sk_s;
    float scale;
};

__device__ __forceinline__ void mla_load16(const uint16_t* p, float out[16]) {
    if (((uintptr_t)p & 15u) == 0u) {
        const uint4* v = (const uint4*)p;
        const uint4 v0 = v[0], v1 = v[1];
        const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
        for (int j = 0; j < 8; ++j) {
            out[2 * j]     = bf16_to_f32((uint16_t)(w[j] & 0xffffu));
            out[2 * j + 1] = bf16_to_f32((uint16_t)(w[j] >> 16));
        }
    } else {
        for (int j = 0; j < 16; ++j) out[j] = bf16_to_f32(p[j]);
    }
}

__device__ __forceinline__ void mla_load16_i8(const int8_t* p, float scale, float out[16]) {
    if (((uintptr_t)p & 3u) == 0u) {
        const uint32_t* w = (const uint32_t*)p;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t x = w[k];
#pragma unroll
            for (int b = 0; b < 4; ++b) out[4 * k + b] = (float)(int8_t)(x >> (8 * b)) * scale;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = (float)p[j] * scale;
    }
}

template <typename K, bool HAS_ROPE, bool HAS_SINK, bool SINK_BF16>
__global__ __launch_bounds__(128) void attend_mla_sparse(MlaSparseMeta m) {
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int r     = (int)blockIdx.x;
    const int h     = (int)blockIdx.y * 4 + wid;
    const int split = (int)blockIdx.z;
    if (r >= m.rows || h >= m.heads) return;

    const int raw_live = m.len[(long)r * m.ln_s];
    const int live     = min(max(raw_live, 0), m.max_sel);
    const int begin    = (int)((long)live * split / m.splits);
    const int end      = (int)((long)live * (split + 1) / m.splits);

    float qv[16];
    mla_load16(m.q + (long)r * m.q_r + (long)h * m.q_h + lane * 16, qv);
    float rq0 = 0.0f, rq1 = 0.0f;
    if (HAS_ROPE) {
        const uint16_t* qp = m.q_rope + (long)r * m.qr_r + (long)h * m.qr_h + lane * 2;
        rq0 = bf16_to_f32(qp[0]);
        rq1 = bf16_to_f32(qp[1]);
    }

    float max_score = -INFINITY;
    float den       = 0.0f;
    float val[16]   = {};

    const K* const kv_base = (const K*)m.kv;
    for (int k = begin; k < end; ++k) {
        const long sl = (long)m.slots[(long)r * m.sl_r + (long)k * m.sl_c];
        if (sl < 0 || sl >= m.max_slots) continue;
        const K* row = kv_base + (sl / m.bs) * m.kv_p + (sl % m.bs) * m.kv_t;
        float kv[16];
        float dot = 0.0f;
        if constexpr (std::is_same_v<K, int8_t>) {
            constexpr int kRopeCols = HAS_ROPE ? 64 : 0;
            constexpr int kHalf     = (kMlaD + kRopeCols) / 2;
            const uint8_t* sp = (const uint8_t*)(row + kMlaD + kRopeCols);
            const uint16_t b0 = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
            const uint16_t b1 = (uint16_t)sp[2] | ((uint16_t)sp[3] << 8);
            const float ks = (float)__builtin_bit_cast(_Float16, b0);
            const float vs = (float)__builtin_bit_cast(_Float16, b1);
            mla_load16_i8(row + lane * 16, lane * 16 < kHalf ? ks : vs, kv);
            if (HAS_ROPE)
                dot = (rq0 * (float)row[kMlaD + lane * 2] +
                       rq1 * (float)row[kMlaD + lane * 2 + 1]) * vs;
        } else {
            mla_load16(row + lane * 16, kv);
            if (HAS_ROPE)
                dot = rq0 * bf16_to_f32(row[kMlaD + lane * 2]) +
                      rq1 * bf16_to_f32(row[kMlaD + lane * 2 + 1]);
        }
        for (int j = 0; j < 16; ++j) dot += qv[j] * kv[j];
        const float sc = r4d_wave_sum(dot) * m.scale;
        if (den == 0.0f) {
            max_score = sc;
            den       = 1.0f;
            for (int j = 0; j < 16; ++j) val[j] = kv[j];
        } else {
            const float nm    = fmaxf(max_score, sc);
            const float alpha = expf(max_score - nm);
            const float beta  = expf(sc - nm);
            den = den * alpha + beta;
            for (int j = 0; j < 16; ++j) val[j] = val[j] * alpha + kv[j] * beta;
            max_score = nm;
        }
    }

    if (m.splits == 1) {
        uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
        if (den > 0.0f) {
            if (HAS_SINK) {
                const float sk = SINK_BF16
                    ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sk_s])
                    : ((const float*)m.sinks)[(long)h * m.sk_s];
                const float mx  = fmaxf(max_score, sk);
                const float wk  = expf(max_score - mx);
                const float ws  = expf(sk - mx);
                const float inv = 1.0f / (den * wk + ws);
                for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16((val[j] * wk) * inv);
            } else {
                const float inv = 1.0f / den;
                for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(val[j] * inv);
            }
        } else {
            for (int j = 0; j < 16; ++j) op[j] = 0;
        }
        return;
    }

    float* sp = (float*)m.scratch + ((long)(r * m.heads + h) * m.splits + split) * kMlaPart;
    for (int j = 0; j < 16; ++j) sp[lane * 16 + j] = val[j];
    if (lane == 0) {
        sp[kMlaD]     = max_score;
        sp[kMlaD + 1] = den;
    }
}

template <bool HAS_SINK, bool SINK_BF16>
__global__ __launch_bounds__(128) void merge_mla_sparse(MlaSparseMeta m) {
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x;
    const int h    = (int)blockIdx.y * 4 + wid;
    if (r >= m.rows || h >= m.heads) return;

    const float* base = (const float*)m.scratch + (long)(r * m.heads + h) * m.splits * kMlaPart;
    bool any = false;
    float max_score = -INFINITY;
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kMlaPart;
        const float pd  = sp[kMlaD + 1];
        if (pd > 0.0f) {
            const float pm = sp[kMlaD];
            max_score = any ? fmaxf(max_score, pm) : pm;
            any = true;
        }
    }

    uint16_t* op = m.out + (long)r * m.o_r + (long)h * m.o_h + lane * 16;
    if (!any) {
        for (int j = 0; j < 16; ++j) op[j] = 0;
        return;
    }

    float den = 0.0f;
    if (HAS_SINK) {
        const float sk = SINK_BF16
            ? bf16_to_f32(((const uint16_t*)m.sinks)[(long)h * m.sk_s])
            : ((const float*)m.sinks)[(long)h * m.sk_s];
        max_score = fmaxf(max_score, sk);
        den = expf(sk - max_score);
    }

    float acc[16] = {};
    for (int s = 0; s < m.splits; ++s) {
        const float* sp = base + (long)s * kMlaPart;
        const float pd  = sp[kMlaD + 1];
        if (pd > 0.0f) {
            const float w = expf(sp[kMlaD] - max_score);
            den += pd * w;
            for (int j = 0; j < 16; ++j) acc[j] += sp[lane * 16 + j] * w;
        }
    }

    const float inv = 1.0f / den;
    for (int j = 0; j < 16; ++j) op[j] = f32_to_bf16(acc[j] * inv);
}

/* The prefill form's key list (r4d_latent_mqa_wmma.h): the row's first `length` slots. */
template <typename K>
struct MlaSparseSrc {
    struct Meta {
        r4d_lmqa::Common c;
        const K*         kv;
        const int32_t*   slots;
        const int32_t*   len;
        int  bs, max_sel, max_slots;
        long kv_p, kv_t, sl_r, sl_c, ln_s;
    };
    const int32_t* row = nullptr;
    __device__ int init(const Meta& M, int r) {
        row = M.slots + (long)r * M.sl_r;
        return min(max(M.len[(long)r * M.ln_s], 0), M.max_sel);
    }
    __device__ const void* key(const Meta& M, int k) const {
        const int sl = row[(long)k * M.sl_c];
        if (sl < 0 || sl >= M.max_slots) return nullptr;
        return M.kv + (long)(sl / M.bs) * M.kv_p + (long)(sl % M.bs) * M.kv_t;
    }
};

} /* namespace */

extern "C" int r4d_rad_dsa_index_store(const RadArgs* a, RadStream s) {
    const RadTensor* k     = r4d_opt(a, 0);
    const RadTensor* ks    = r4d_opt(a, 1);
    const RadTensor* sm    = r4d_opt(a, 2);
    const RadTensor* cache = r4d_opt(a, 3);
    if (!k || !ks || !sm || !cache) return R4D_NO(RAD_E_INVAL);
    if (!is_f8e4m3(k) || !is_f32(ks) || !is_i32(sm) || !is_u8(cache))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t = sm->rank >= 1 ? (long)sm->shape[0] : 0;
    const long M_p = (long)r4d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_p);
    const long n   = (long)r4d_geti_or(a, "n", 0);
    const long bs  = (long)r4d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > INT_MAX - 3 || n != 128 || bs < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (k->rank != 2 || k->shape[0] < M || k->shape[1] != n || k->stride[1] != 1 ||
        k->stride[0] < n)
        return R4D_NO(RAD_E_SHAPE);
    if (ks->rank == 1) {
        if (ks->shape[0] < M || ks->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    } else if (ks->rank == 2) {
        if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1)
            return R4D_NO(RAD_E_SHAPE);
    } else {
        return R4D_NO(RAD_E_SHAPE);
    }
    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);

    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 ||
        cache->shape[2] != bs || cache->shape[3] < 132 || (cache->shape[3] % 4) != 0 ||
        cache->stride[3] != 1 || cache->stride[2] < cache->shape[3] ||
        (cache->stride[2] % 4) != 0 || cache->stride[0] < bs * cache->stride[2] ||
        (cache->stride[0] % 4) != 0 || ((uintptr_t)cache->data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);

    return R4D_EMIT(s, dsa_index_store_kernel, dim3((unsigned)((M + 3) / 4)), dim3(128), 0,
                    (const uint8_t*)k->data, (const float*)ks->data, (const int32_t*)sm->data,
                    (uint8_t*)cache->data, (int)M, (int)bs, (long)cache->shape[0],
                    (long)k->stride[0], (long)ks->stride[0], (long)sm->stride[0],
                    (long)cache->stride[0], (long)cache->stride[2]);
}

static int token_score_impl(const RadArgs* a, RadStream s, bool packed) {
    if (!a || !a->t || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1], gate = a->t[2];
    const RadTensor &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = r4d_opt(a, 8);
    for (int i = 0; i < 8; ++i)
        if (!a->t[i].data) return R4D_NO(RAD_E_INVAL);

    const long n      = (long)r4d_geti_or(a, "n", 0);
    const long h      = (long)r4d_geti_or(a, "heads", 0);
    const long win    = (long)r4d_geti_or(a, "window", -1);
    const long bs     = (long)r4d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r4d_geti_or(a, "seqs", 0);
    const long part   = (long)r4d_geti_or(a, "row_part", -1);
    const long M_t    = out.rank >= 2 ? (long)out.shape[0] : 0;
    const long M_b    = (long)r4d_geti_or(a, "M", M_t);
    const long M_p    = std::min(M_t, M_b);

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    } else if (h > 0 && q.rank == 2 && q.shape[1] == h * n && q.stride[1] == 1 &&
               qs.rank == 2 && qs.shape[1] == h && gate.rank == 2 && gate.shape[1] == h) {
        q.rank = 3;
        q.shape[2] = n;
        q.shape[1] = h;
        q.stride[2] = 1;
        q.stride[1] = n;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || M_p > 65535 || n != 128 || h < 1 || h > 64 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!is_f8e4m3(&q) || !is_f32(&qs) || !is_f32(&gate) || !is_u8(&cache) ||
        !is_i32(&bt) || !is_i32(&pos) || !is_i32(&cu) || !is_f32(&out))
        return R4D_NO(RAD_E_DTYPE);
    if (cu_part && part < 0) return R4D_NO(RAD_E_INVAL);
    if (cu_part && !is_i32(cu_part)) return R4D_NO(RAD_E_DTYPE);

    const long rows = M_p;
    if (part > 0 && part > INT_MAX / rows) return R4D_NO(RAD_E_SHAPE);
    const long row0 = part > 0 ? part * rows : 0;

    if (out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 ||
        out.shape[1] > INT_MAX - 31 || out.stride[1] != 1 || out.stride[0] < out.shape[1])
        return R4D_NO(RAD_E_SHAPE);
    if (q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[0] > INT_MAX ||
        cache.shape[1] != 1 || cache.shape[2] != bs || cache.shape[3] < 132 ||
        (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 || cache.stride[2] < cache.shape[3] ||
        (cache.stride[2] % 4) != 0 || cache.stride[0] < bs * cache.stride[2] ||
        (cache.stride[0] % 4) != 0 || ((uintptr_t)cache.data & 3) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.shape[1] < 1 ||
        bt.stride[1] < 1 || bt.stride[0] < bt.shape[1] * bt.stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (out.shape[1] > bt.shape[1] * bs) return R4D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    if (part > 0) {
        q.data    = (uint8_t*)q.data + row0 * q.stride[0];
        qs.data   = (float*)qs.data + row0 * qs.stride[0];
        gate.data = (float*)gate.data + row0 * gate.stride[0];
    }

    const float norm = 1.0f / std::sqrt((float)(h * n));
    TokenScoreMeta m{
        (long)q.stride[0], (long)q.stride[1], (long)qs.stride[0], (long)qs.stride[1],
        (long)gate.stride[0], (long)gate.stride[1], (long)cache.stride[0], (long)cache.stride[2],
        (long)bt.stride[0], (long)bt.stride[1], (long)cu.stride[0], (long)pos.stride[0],
        (long)out.stride[0], (int)rows, (int)out.shape[1], (int)bt.shape[0], (int)cache.shape[0],
        (int)bs, (int)win, (int)row0, norm, (int)h, 1
    };
    /* A prefill chunk: 16 tiles a block, so the row's queries are staged once a 512 keys. */
    if (rows >= 64) m.kiter = 16;

    if (cu_part) {
        const int rc = R4D_EMIT(s, dsa_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (long)cu.stride[0], (long)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

#define DSA_SCORE4_LAUNCH(RR)                                                                    \
    R4D_EMIT(s, (dsa_token_score4_kernel<RR>), dim3(gx, gy_u), dim3(kP4Threads), 0,               \
             (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,             \
             (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,      \
             (const int32_t*)cu.data, (float*)out.data, m, rpt, kiter)
    if (packed) {
        if (h != 4) return R4D_NO(RAD_E_SHAPE);
        /* One sequence: a block's rows share a key tile, four rows a query tile. Several
         * sequences: one row a block, its tile holding that row alone. */
        const int rpt   = m.seqs == 1 ? 4 : 1;
        const long tiles = (rows + rpt - 1) / rpt;
        const int rg    = rpt == 1 ? 1 : tiles >= 8 ? 8 : tiles >= 4 ? 4 : tiles >= 2 ? 2 : 1;
        /* Few rows (decode) at a short context: walk fewer key tiles a block, so the grid still
         * fills the device (about 512 blocks) instead of one long block per row. */
        const long nt    = (m.cols + kP4Keys - 1) / kP4Keys;
        const long gy    = (rows + rg * rpt - 1) / (rg * rpt);
        const long want  = std::max(1L, 512L / gy);
        const int kiter  = (int)std::min<long>(kP4Iter, std::max(1L, (nt + want - 1) / want));
        const unsigned gx = (unsigned)((nt + kiter - 1) / kiter);
        const unsigned gy_u = (unsigned)gy;
        if (rg == 8) return DSA_SCORE4_LAUNCH(8);
        if (rg == 4) return DSA_SCORE4_LAUNCH(4);
        if (rg == 2) return DSA_SCORE4_LAUNCH(2);
        return DSA_SCORE4_LAUNCH(1);
    }
#undef DSA_SCORE4_LAUNCH

#define TOKEN_SCORE_LAUNCH(HH, TT)                                                               \
    R4D_EMIT(s, (dsa_token_score_kernel<HH, TT>),                                                \
             dim3((unsigned)((m.cols + 16 * TT * m.kiter - 1) / (16 * TT * m.kiter)),             \
                  (unsigned)m.rows),                                                             \
             dim3((unsigned)(HH * 2)), 0, (const uint8_t*)q.data, (const float*)qs.data,         \
             (const float*)gate.data, (const uint8_t*)cache.data, (const int32_t*)bt.data,       \
             (const int32_t*)pos.data, (const int32_t*)cu.data, (float*)out.data, m)
#define TOKEN_SCORE_TILES(HH)                                                                    \
    do {                                                                                         \
        if (m.cols <= 32) return TOKEN_SCORE_LAUNCH(HH, 1);                                      \
        return TOKEN_SCORE_LAUNCH(HH, 2);                                                        \
    } while (0)

    if (h <= 16) TOKEN_SCORE_TILES(16);
    if (h <= 32) TOKEN_SCORE_TILES(32);
    if (h <= 48) TOKEN_SCORE_TILES(48);
    TOKEN_SCORE_TILES(64);
#undef TOKEN_SCORE_TILES
#undef TOKEN_SCORE_LAUNCH
}

extern "C" int r4d_rad_dsa_token_score(const RadArgs* a, RadStream s) {
    return token_score_impl(a, s, false);
}

extern "C" int r4d_rad_dsa_token_score_h4(const RadArgs* a, RadStream s) {
    return token_score_impl(a, s, true);
}

/* ====================================================================== dsa_token_select, split */

/* The selection of dsa_token_select_batched_kernel with one row over many blocks. A row's keys
 * are cut into chunks of kSpChunk; a block owns one chunk, so a 1M-key row fills the device. The
 * threshold comes from four 8-bit radix passes: each pass writes one histogram per chunk, one
 * block picks the bin that holds the topk-th key, and the next pass narrows to it. Then one pass
 * counts the hi and tie keys per chunk, a scan gives each chunk its offsets, and one pass writes
 * the slots. Same tie rule and slot order as the single-block kernel; everything is in order of
 * token, so the result is deterministic. Scratch per row: the state, the chunk histograms, and
 * the chunk counts. */
constexpr int kSpThreads = 256;
constexpr int kSpChunk   = 4096;
constexpr int kSpItems   = kSpChunk / kSpThreads;   /* keys a thread takes in a chunk */
constexpr int kSpState   = 8;                       /* seq, rem_end, fixed, want, -, -, done, n_hi */

static inline long sp_stride(long cmax) { return kSpState + 256 * cmax + 2 * cmax; }
static inline long sp_cmax(long nb, long bs) { return (nb * bs + kSpChunk - 1) / kSpChunk; }
/* The split pipeline pays off for decode-sized batches over long rows. Measured on prefill
 * chunks (M = 2048, run in groups of kSpGroup rows) it is about 1.5x slower than the batched
 * single-block kernel, so those keep the batched kernel. */
constexpr int kSpGroup = 64;   /* rows per split group: scratch is per group, not per batch */
static inline bool sel_split(long M, long nb, long bs, long win) {
    return win == 0 && M <= 64 && sp_cmax(nb, bs) >= 4;
}

__device__ __forceinline__ uint32_t sp_key(const float* sc, const int32_t* tb, int bs, long bt_cs,
                                           int tok) {
    const int32_t pg = tb[(long)(tok / bs) * bt_cs];
    const int32_t slot = (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    return dsa_keyof(sc ? sc[tok] : 0.0f, slot);
}

__global__ __launch_bounds__(kSpThreads) void dsa_sel_init_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, uint32_t* __restrict__ ws, long stride,
    int nb, int bs, int topk, int win, int nseq, int s_cols, long pos_s, long cu_s, int row0) {
    const int m  = (int)blockIdx.x;   /* row within the group; cu and pos use the batch row */
    const int mg = m + row0;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (long)m * stride;
    int seq = -1;
    for (int i = 0; i < nseq; ++i)
        if (mg >= cu[(long)i * cu_s] && mg < cu[(long)(i + 1) * cu_s]) seq = i;
    const int p = (seq >= 0) ? pos[(long)mg * pos_s] : -1;
    int rem = 0;
    if (seq >= 0 && p >= 0) {
        const int max_tok = nb * bs;
        const int win_lo  = max(0, p - win + 1);
        const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
        rem = min(win_lo, sc_lim);
    }
    st[0] = (uint32_t)seq;
    st[1] = (uint32_t)rem;
    st[2] = 0u;
    st[3] = (uint32_t)topk;
    st[6] = (rem <= topk) ? 1u : 0u;   /* no threshold needed: every nonzero key is hi */
    st[7] = 0u;
}

/* Pass `sh` of the radix: this chunk's histogram of the digit, over the keys that match the
 * threshold prefix found so far. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_hist_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int bs, long bt_rs, long bt_cs, long s_ld, int sh) {
    __shared__ uint32_t h[256];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    const int rem = (int)st[1];
    if (st[6] || c * kSpChunk >= rem) return;
    const int seq = (int)st[0];
    const uint32_t fixed = st[2];
    const uint32_t mask  = (sh == 24) ? 0u : (0xFFFFFFFFu << (sh + 8));
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    h[t] = 0u;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
            if (k != 0u && (k & mask) == (fixed & mask)) atomicAdd(&h[(k >> sh) & 255u], 1u);
        }
    }
    __syncthreads();
    ws[(long)m * stride + kSpState + (long)c * 256 + t] = h[t];
}

/* The bin of pass `sh` that holds the topk-th key, from the chunk histograms. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_choose_kernel(
    uint32_t* __restrict__ ws, long stride, int sh) {
    __shared__ uint32_t tot[256], suf[256], wsum[kSelWaves];
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    const bool done = st[6] != 0u;   /* uniform across the block */
    if (done) return;
    const int nch = ((int)st[1] + kSpChunk - 1) / kSpChunk;
    uint32_t s = 0;
    for (int c = 0; c < nch; ++c) s += ws[(long)m * stride + kSpState + (long)c * 256 + t];
    tot[t] = s;
    /* Read this pass's state before sel_bin_suffix's barriers: the winning thread below rewrites
     * st[2] / st[3], and a wave reading them after that write would act on the next pass's state
     * (a second "winner" then ORs its bin into the threshold). */
    const uint32_t want = st[3], fixed = st[2];
    __syncthreads();
    sel_bin_suffix(tot, suf, wsum);
    if (sh == 24 && suf[0] <= want) {   /* every nonzero key is taken */
        if (t == 0) { st[2] = 0u; st[6] = 1u; }
        return;
    }
    const uint32_t after = (t + 1 < 256) ? suf[t + 1] : 0u;
    if (suf[t] >= want && after < want) {
        st[2] = fixed | ((uint32_t)t << sh);
        st[3] = want - after;
    }
}

/* Hi and tie counts per chunk. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_cnt_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int topk, int bs, long bt_rs, long bt_cs, long s_ld) {
    __shared__ uint32_t ch_h, ch_e;
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int rem = (int)st[1];
    if (c * kSpChunk >= rem) {
        if (t == 0) { cnt_h[c] = 0u; cnt_e[c] = 0u; }
        return;
    }
    const int seq = (int)st[0];
    const uint32_t T = st[2];
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);
    const bool all = rem <= topk;
    if (t == 0) { ch_h = 0u; ch_e = 0u; }
    __syncthreads();
    uint32_t lh = 0, le = 0;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const uint32_t k = sp_key(sc, tb, bs, bt_cs, b);
            lh += (k != 0u && (all || k > T)) ? 1u : 0u;
            le += (k != 0u && !all && k == T) ? 1u : 0u;
        }
    }
    atomicAdd(&ch_h, lh);
    atomicAdd(&ch_e, le);
    __syncthreads();
    if (t == 0) { cnt_h[c] = ch_h; cnt_e[c] = ch_e; }
}

/* Exclusive scan of the chunk counts (one thread, cmax entries); n_hi is the row's hi total. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_scan_kernel(
    uint32_t* __restrict__ ws, long stride, long cmax) {
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    uint32_t* st = ws + (long)m * stride;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    uint32_t ah = 0, ae = 0;
    for (long c = 0; c < cmax; ++c) {
        const uint32_t h = cnt_h[c], e = cnt_e[c];
        cnt_h[c] = ah;
        cnt_e[c] = ae;
        ah += h;
        ae += e;
    }
    st[7] = ah;
}

/* Slots: the chunk's hi keys at its offset, its tie keys at the offset within the tie group. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_write_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt, uint32_t* __restrict__ ws,
    long stride, long cmax, int topk, int bs, long bt_rs, long bt_cs, long s_ld,
    int32_t* __restrict__ slots, long o_ld) {
    __shared__ uint32_t wh[kSpItems * kSelWaves], we[kSpItems * kSelWaves];
    const int c = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    uint32_t* st = ws + (long)m * stride;
    const int rem = (int)st[1];
    if (c * kSpChunk >= rem) return;
    uint32_t* cnt_h = st + kSpState + 256 * cmax;
    uint32_t* cnt_e = cnt_h + cmax;
    const int seq = (int)st[0];
    const uint32_t T = st[2], need = st[3];
    const bool all = rem <= topk;
    const float* sc = scores ? scores + (long)m * s_ld : nullptr;
    const int32_t* tb = bt + (long)seq * bt_rs;
    const int32_t* ptb = tb;
    int32_t* ou = slots + (long)m * o_ld;
    const int b_lo = c * kSpChunk, b_hi = min(rem, b_lo + kSpChunk);

    unsigned long long mh[kSpItems], me[kSpItems];
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        const int b = b_lo + u * kSpThreads + t;
        uint32_t k = 0u;
        if (b < b_hi) k = sp_key(sc, ptb, bs, bt_cs, b);
        const bool hi = (k != 0u) && (all || k > T);
        const bool eq = (k != 0u) && !all && (k == T);
        mh[u] = __ballot(hi);
        me[u] = __ballot(eq);
        if (lane == 0) {
            wh[u * kSelWaves + wave] = (uint32_t)__popcll(mh[u]);
            we[u * kSelWaves + wave] = (uint32_t)__popcll(me[u]);
        }
    }
    __syncthreads();
    uint32_t run_h = cnt_h[c], run_e = cnt_e[c];
    const unsigned long long below = (1ull << lane) - 1ull;
#pragma unroll
    for (int u = 0; u < kSpItems; ++u) {
        uint32_t off_h = 0, off_e = 0, tot_h = 0, tot_e = 0;
        for (int w = 0; w < kSelWaves; ++w) {
            const uint32_t ch = wh[u * kSelWaves + w], ce = we[u * kSelWaves + w];
            if (w < wave) { off_h += ch; off_e += ce; }
            tot_h += ch;
            tot_e += ce;
        }
        const int b = b_lo + u * kSpThreads + t;
        if (b < b_hi) {
            const bool hi = (mh[u] >> lane) & 1ull;
            const bool eq = (me[u] >> lane) & 1ull;
            const uint32_t rh = run_h + off_h + (uint32_t)__popcll(mh[u] & below);
            const uint32_t re = run_e + off_e + (uint32_t)__popcll(me[u] & below);
            if (hi && rh < (uint32_t)topk) {
                const int32_t pg = ptb[(long)(b / bs) * bt_cs];
                ou[rh] = (pg >= 0) ? (int32_t)(pg * bs + (b % bs)) : -1;
            }
            if (eq && re < need) {
                const int32_t pg = ptb[(long)(b / bs) * bt_cs];
                ou[(uint32_t)topk - need + re] = (pg >= 0) ? (int32_t)(pg * bs + (b % bs)) : -1;
            }
        }
        run_h += tot_h;
        run_e += tot_e;
    }
}

/* The output tail: the slots beyond the selected count are -1, and the length is written. */
__global__ __launch_bounds__(kSpThreads) void dsa_sel_fin_kernel(
    uint32_t* __restrict__ ws, long stride, long cmax, int topk, int32_t* __restrict__ slots,
    int32_t* __restrict__ length, long o_ld, long len_s) {
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    uint32_t* st = ws + (long)m * stride;
    const int rem = (int)st[1];
    const uint32_t T = st[2];
    const uint32_t total = (rem > topk && T != 0u) ? (uint32_t)topk : st[7];
    int32_t* ou = slots + (long)m * o_ld;
    for (int i = (int)total + t; i < topk; i += kSpThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total;
}

/* The split pipeline (dsa_sel_*_kernel) for one batch of rows; see the kernels above. */
static int select_split_launch(const RadArgs* a, RadStream s, const float* scores,
                               const int32_t* bt, const int32_t* pos, const int32_t* cu,
                               int32_t* slots, int32_t* length, int nb, int bs, int topk, int win,
                               int nseq, int s_cols, long s_ld, long bt_rs, long bt_cs, long o_ld,
                               long pos_s, long cu_s, long len_s, long M, int row0) {
    const long cmax   = sp_cmax(nb, bs);
    const long stride = sp_stride(cmax);
    uint32_t* ws      = (uint32_t*)a->scratch;
    int rc = R4D_EMIT(s, dsa_sel_init_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, scores,
                      pos, cu, ws, stride, nb, bs, topk, win, nseq, s_cols, pos_s, cu_s, row0);
    if (rc != RAD_OK) return rc;
    for (int sh = 24; sh >= 0; sh -= 8) {
        rc = R4D_EMIT(s, dsa_sel_hist_kernel, dim3((unsigned)cmax, (unsigned)M), dim3(kSpThreads),
                      0, scores, bt, ws, stride, cmax, bs, bt_rs, bt_cs, s_ld, sh);
        if (rc != RAD_OK) return rc;
        rc = R4D_EMIT(s, dsa_sel_choose_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride,
                      sh);
        if (rc != RAD_OK) return rc;
    }
    rc = R4D_EMIT(s, dsa_sel_cnt_kernel, dim3((unsigned)cmax, (unsigned)M), dim3(kSpThreads), 0,
                  scores, bt, ws, stride, cmax, topk, bs, bt_rs, bt_cs, s_ld);
    if (rc != RAD_OK) return rc;
    rc = R4D_EMIT(s, dsa_sel_scan_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride, cmax);
    if (rc != RAD_OK) return rc;
    rc = R4D_EMIT(s, dsa_sel_write_kernel, dim3((unsigned)cmax, (unsigned)M), dim3(kSpThreads), 0,
                  scores, bt, ws, stride, cmax, topk, bs, bt_rs, bt_cs, s_ld, slots, o_ld);
    if (rc != RAD_OK) return rc;
    return R4D_EMIT(s, dsa_sel_fin_kernel, dim3((unsigned)M), dim3(kSpThreads), 0, ws, stride,
                    cmax, topk, slots, length, o_ld, len_s);
}

/* The engine sizes scratch from the op's params alone (no tensors), so this is sized for the
 * largest table the split serves: kSpMaxChunks chunks, 1M tokens. The launch takes the split only
 * when the scratch it got covers the table's own chunk count; a longer table takes the batched
 * kernel. It is sized once a band, at the band's upper bound M (core/plugin/bands.cpp), and this
 * row cuts no band at 64: a plugin whose score plane holds more than 64 rows (NemoChonk's 128 at
 * max_ctx 262144) resolves one band reaching past 64, and its decode launches must still find the
 * split's scratch. So the size is for min(M, 64) rows, the most a split launch serves (sel_split). */
constexpr long kSpMaxChunks = (1l << 20) / kSpChunk;
extern "C" int64_t r4d_rad_dsa_token_select_nemo_scratch(const RadArgs* a) {
    const long M = (long)r4d_geti_or(a, "M", 0);
    if (M < 1) return 0;
    return (int64_t)std::min(M, (long)kSpGroup) * sp_stride(kSpMaxChunks) * 4;
}

static int token_select_impl(const RadArgs* a, RadStream s, bool batched) {
    if (!a || !a->t || a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* scores = r4d_opt(a, 0);
    const RadTensor* bt     = r4d_opt(a, 1);
    const RadTensor* pos    = r4d_opt(a, 2);
    const RadTensor* cu     = r4d_opt(a, 3);
    const RadTensor* slots  = r4d_opt(a, 4);
    const RadTensor* length = r4d_opt(a, 5);
    if (!bt || !pos || !cu || !slots || !length) return R4D_NO(RAD_E_INVAL);

    if ((scores && !is_f32(scores)) || !is_i32(bt) || !is_i32(pos) || !is_i32(cu) ||
        !is_i32(slots) || !is_i32(length))
        return R4D_NO(RAD_E_DTYPE);

    const long M_t    = pos->rank >= 1 ? (long)pos->shape[0] : 0;
    const long M_p    = (long)r4d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_p);
    const long topk   = (long)r4d_geti_or(a, "topk", 0);
    const long win    = (long)r4d_geti_or(a, "window", -1);
    const long bs     = (long)r4d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r4d_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1)
        return R4D_NO(RAD_E_SHAPE);

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[0] > INT_MAX || bt->shape[1] < 1 ||
        bt->stride[1] < 1 || bt->stride[0] < bt->shape[1] * bt->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return R4D_NO(RAD_E_SHAPE);
    if (length->rank != 1 || length->shape[0] < M || length->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (scores && (scores->rank != 2 || scores->shape[0] < M || scores->shape[1] < 1 ||
                   scores->stride[1] != 1 || scores->stride[0] < scores->shape[1]))
        return R4D_NO(RAD_E_SHAPE);

    const long max_tok = bt->shape[1] * bs;
    const long sc_lim  = scores ? std::min<long>(scores->shape[1], max_tok) : max_tok;
    int cap = (M <= kSelMaxM) ? select_lds_cap() : 0;
    if ((long)cap > sc_lim) cap = (int)sc_lim;

    /* NemoChonk with scratch: the row over many blocks; without, the single-block kernel */
    if (batched && sel_split(M, (long)bt->shape[1], bs, win) && a->scratch &&
        a->scratch_bytes >= M * sp_stride(sp_cmax((long)bt->shape[1], bs)) * 4) {
        for (long g0 = 0; g0 < M; g0 += kSpGroup) {
            const long gm = std::min(M - g0, (long)kSpGroup);
            const int rc = select_split_launch(
                a, s, scores ? (const float*)scores->data + g0 * (long)scores->stride[0] : nullptr,
                (const int32_t*)bt->data, (const int32_t*)pos->data, (const int32_t*)cu->data,
                (int32_t*)slots->data + g0 * (long)slots->stride[0],
                (int32_t*)length->data + g0 * (long)length->stride[0], (int)bt->shape[1], (int)bs,
                (int)topk, (int)win, (int)bt->shape[0], scores ? (int)scores->shape[1] : 0,
                scores ? (long)scores->stride[0] : 0l, (long)bt->stride[0], (long)bt->stride[1],
                (long)slots->stride[0], (long)pos->stride[0], (long)cu->stride[0],
                (long)length->stride[0], gm, (int)g0);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }
    const auto kern = batched ? dsa_token_select_batched_kernel : dsa_token_select_kernel;
    return R4D_EMIT(s, kern, dim3((unsigned)M), dim3(kSelThreads),
                    (size_t)cap * sizeof(uint32_t),
                    scores ? (const float*)scores->data : nullptr,
                    (const int32_t*)bt->data, (const int32_t*)pos->data,
                    (const int32_t*)cu->data, (int32_t*)slots->data, (int32_t*)length->data,
                    (int)bt->shape[1], (int)bs, (int)topk, (int)win, (int)bt->shape[0],
                    scores ? (int)scores->shape[1] : 0,
                    scores ? (long)scores->stride[0] : 0l,
                    (long)bt->stride[0], (long)bt->stride[1], (long)slots->stride[0],
                    (long)pos->stride[0], (long)cu->stride[0], (long)length->stride[0], cap);
}

extern "C" int r4d_rad_dsa_token_select(const RadArgs* a, RadStream s) {
    return token_select_impl(a, s, false);
}

extern "C" int r4d_rad_dsa_token_select_nemo(const RadArgs* a, RadStream s) {
    return token_select_impl(a, s, true);
}

extern "C" int64_t r4d_rad_mla_attn_sparse_scratch(const RadArgs* a) {
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    long rows        = (long)r4d_geti_or(a, "M", 0);
    if (rows <= 0 && r4d_opt(a, 0)) rows = (long)r4d_opt(a, 0)->shape[0];
    if (heads < 1 || heads > 64 || rows < 1) return 0;
    const long cap = std::min(rows, (long)kMlaSplitMaxRows);
    return (int64_t)cap * heads * mla_sparse_splits(heads) * kMlaPart * 4;
}

extern "C" int r4d_rad_mla_attn_sparse(const RadArgs* a, RadStream s) {
    const RadTensor* q     = r4d_opt(a, 0);
    const RadTensor* qr    = r4d_opt(a, 1);
    const RadTensor* kv    = r4d_opt(a, 2);
    const RadTensor* slots = r4d_opt(a, 3);
    const RadTensor* len   = r4d_opt(a, 4);
    const RadTensor* sinks = r4d_opt(a, 5);
    const RadTensor* out   = r4d_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return R4D_NO(RAD_E_INVAL);

    const long M_t   = q->rank >= 2 ? (long)q->shape[0] : 0;
    const long M_p   = (long)r4d_geti_or(a, "M", M_t);
    const long M     = std::min(M_t, M_p);
    const long heads = (long)r4d_geti_or(a, "heads", 0);
    const long L     = (long)r4d_geti_or(a, "latent_dim", 0);
    const long R     = (long)r4d_geti_or(a, "rope_dim", 0);
    const long bs    = (long)r4d_geti_or(a, "block_size", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const char* kvd   = r4d_gets(a, "kv_dtype");

    const bool i8_kv = kvd && !std::strcmp(kvd, "i8");
    if (kvd && *kvd && !i8_kv && std::strcmp(kvd, "bf16"))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (R > 0 && !qr) return R4D_NO(RAD_E_INVAL);
    if (!is_bf16(q) || !(i8_kv ? is_i8(kv) : is_bf16(kv)) ||
        !is_bf16(out) || (R > 0 && !is_bf16(qr)) || !is_i32(slots) || !is_i32(len) ||
        (sinks && !is_f32(sinks) && !is_bf16(sinks)))
        return R4D_NO(RAD_E_DTYPE);

    if (M_t < 1 || M_p < 1 || M < 1 || M > 65535 || heads < 1 || heads > 64 || L != kMlaD ||
        (R != 0 && R != kMlaRD) || bs < 1 || bs > 256)
        return R4D_NO(RAD_E_SHAPE);
    if (!std::isfinite(scale) || scale <= 0.0f) return R4D_NO(RAD_E_INVAL);

    long q_r = 0, q_h = 0, qr_r = 0, qr_h = 0, o_r = 0, o_h = 0;
    if (!parse_head_mat_bf16(q, M, heads, L, &q_r, &q_h)) return R4D_NO(RAD_E_SHAPE);
    if (R > 0 && !parse_head_mat_bf16(qr, M, heads, R, &qr_r, &qr_h)) return R4D_NO(RAD_E_SHAPE);
    if (!parse_head_mat_bf16(out, M, heads, L, &o_r, &o_h)) return R4D_NO(RAD_E_SHAPE);

    const long row_elems = L + R + (i8_kv ? 4 : 0);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row_elems || kv->stride[3] != 1 || kv->stride[2] < row_elems ||
        kv->stride[0] < bs * kv->stride[2])
        return R4D_NO(RAD_E_SHAPE);
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->stride[1] < 1 || slots->stride[0] < slots->shape[1] * slots->stride[1])
        return R4D_NO(RAD_E_SHAPE);
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return R4D_NO(RAD_E_SHAPE);
    if (sinks && (sinks->rank != 1 || sinks->shape[0] < heads || sinks->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);

    const long sc_slots = (a && a->scratch) ? (long)(a->scratch_bytes / (kMlaPart * 4)) : 0;
    int splits = mla_sparse_splits(heads);
    if (M * heads * splits > sc_slots) splits = (int)std::max(1l, sc_slots / (M * heads));

    MlaSparseMeta m{};
    m.q         = (const uint16_t*)q->data;
    m.q_rope    = (R > 0) ? (const uint16_t*)qr->data : nullptr;
    m.kv        = kv->data;
    m.slots     = (const int32_t*)slots->data;
    m.len       = (const int32_t*)len->data;
    m.sinks     = sinks ? sinks->data : nullptr;
    m.scratch   = splits > 1 ? a->scratch : nullptr;
    m.out       = (uint16_t*)out->data;
    m.rows      = (int)M;
    m.heads     = (int)heads;
    m.bs        = (int)bs;
    m.max_sel   = (int)slots->shape[1];
    m.splits    = splits;
    m.max_slots = (long)kv->shape[0] * bs;
    m.q_r       = q_r;
    m.q_h       = q_h;
    m.qr_r      = qr_r;
    m.qr_h      = qr_h;
    m.o_r       = o_r;
    m.o_h       = o_h;
    m.kv_p      = (long)kv->stride[0];
    m.kv_t      = (long)kv->stride[2];
    m.sl_r      = (long)slots->stride[0];
    m.sl_c      = (long)slots->stride[1];
    m.ln_s      = (long)len->stride[0];
    m.sk_s      = sinks ? (long)sinks->stride[0] : 0l;
    m.scale     = scale;

    const bool has_rope  = R > 0;
    const bool has_sink  = sinks != nullptr;
    const bool sink_bf16 = sinks && is_bf16(sinks);

    /* A prefill chunk: one 16/32/48/64-head WMMA workgroup a row (r4d_latent_mqa_wmma.h). */
    const bool kv_ok = i8_kv
        ? r4d_lmqa::aligned4_b(kv->data, (long)kv->stride[0], (long)kv->stride[2])
        : r4d_lmqa::aligned16(kv->data, (long)kv->stride[0], (long)kv->stride[2]);
    if (M >= r4d_lmqa::kMinRows && r4d_lmqa::heads_ok(heads) &&
        (long)kv->shape[0] * bs <= INT_MAX &&
        r4d_lmqa::aligned16(q->data, q_r, q_h) && r4d_lmqa::aligned16(out->data, o_r, o_h) &&
        kv_ok && (!has_rope || r4d_lmqa::aligned16(qr->data, qr_r, qr_h))) {
        auto launch_wmma = [&](auto kv_t) -> int {
            using K = decltype(kv_t);
            constexpr bool kI8 = std::is_same_v<K, int8_t>;
            typename MlaSparseSrc<K>::Meta w{};
            w.c.q      = m.q;
            w.c.q_rope = m.q_rope;
            w.c.out    = m.out;
            w.c.sinks  = m.sinks;
            w.c.q_r    = q_r;  w.c.q_h  = q_h;
            w.c.qr_r   = qr_r; w.c.qr_h = qr_h;
            w.c.o_r    = o_r;  w.c.o_h  = o_h;
            w.c.sk_s   = m.sk_s;
            w.c.scale  = scale;
            w.kv        = (const K*)m.kv;
            w.slots     = m.slots;
            w.len       = m.len;
            w.bs        = (int)bs;
            w.max_sel   = m.max_sel;
            w.max_slots = (int)m.max_slots;
            w.kv_p = m.kv_p; w.kv_t = m.kv_t; w.sl_r = m.sl_r; w.sl_c = m.sl_c; w.ln_s = m.ln_s;
            auto wl = [&](auto hh, auto rp, auto sk) -> int {
                constexpr int HH = decltype(hh)::value, RP = decltype(rp)::value, SK = decltype(sk)::value;
                return R4D_EMIT(s, (r4d_lmqa::latent_mqa_wmma<MlaSparseSrc<K>, HH, RP, SK, kI8>),
                                dim3((unsigned)M), dim3(r4d_lmqa::wmma_threads(HH)), 0, w);
            };
            auto wh = [&](auto rp, auto sk) -> int {
                if (heads == 16) return wl(std::integral_constant<int, 16>{}, rp, sk);
                if (heads == 32) return wl(std::integral_constant<int, 32>{}, rp, sk);
                if (heads == 48) return wl(std::integral_constant<int, 48>{}, rp, sk);
                return wl(std::integral_constant<int, 64>{}, rp, sk);
            };
            using R0 = std::integral_constant<int, 0>;
            using R64 = std::integral_constant<int, 64>;
            using S0 = std::integral_constant<int, 0>;
            using S1 = std::integral_constant<int, 1>;
            using S2 = std::integral_constant<int, 2>;
            if (has_rope) return !has_sink ? wh(R64{}, S0{}) : sink_bf16 ? wh(R64{}, S2{}) : wh(R64{}, S1{});
            return !has_sink ? wh(R0{}, S0{}) : sink_bf16 ? wh(R0{}, S2{}) : wh(R0{}, S1{});
        };
        if (i8_kv) return launch_wmma(int8_t{});
        return launch_wmma(uint16_t{});
    }

    const dim3 agrid((unsigned)M, (unsigned)((heads + 3) / 4), (unsigned)splits);
    const dim3 mgrid((unsigned)M, (unsigned)((heads + 3) / 4));

    auto launch = [&](auto kv_t, auto rp, auto hs, auto sb) -> int {
        using K = decltype(kv_t);
        constexpr bool HR = decltype(rp)::value;
        constexpr bool HS = decltype(hs)::value;
        constexpr bool SB = decltype(sb)::value;
        const int rc = R4D_EMIT(s, (attend_mla_sparse<K, HR, HS, SB>), agrid, dim3(128), 0, m);
        if (rc != RAD_OK || splits <= 1) return rc;
        return R4D_EMIT(s, (merge_mla_sparse<HS, SB>), mgrid, dim3(128), 0, m);
    };

    auto dispatch = [&](auto kv_t) -> int {
        if (has_rope) {
            if (!has_sink) return launch(kv_t, std::true_type{}, std::false_type{}, std::false_type{});
            if (sink_bf16) return launch(kv_t, std::true_type{}, std::true_type{}, std::true_type{});
            return launch(kv_t, std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (!has_sink) return launch(kv_t, std::false_type{}, std::false_type{}, std::false_type{});
            if (sink_bf16) return launch(kv_t, std::false_type{}, std::true_type{}, std::true_type{});
            return launch(kv_t, std::false_type{}, std::true_type{}, std::false_type{});
        }
    };
    if (i8_kv) return dispatch(int8_t{});
    return dispatch(uint16_t{});
}
