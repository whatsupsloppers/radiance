/* gputail.hip -- rank-side and tail-side HIP kernels for the modular GpuTail backend.
 *
 * Rank GPU:
 *   - gt_post_k / r4dchain_gt_post_k: partitions routed experts by checking live wtab pointers
 *     against Mover::peer_ranges(), strips Tier::PeerVRAM experts from rank eoff/sorted, and
 *     publishes their peer pointers + activations into the host-mapped Mailbox.
 *   - gt_merge_k / r4dchain_gt_merge_k: waits for gdone and copies reduced rows into edn.
 *   - gt_merge_add_k / r4dchain_gt_merge_add_k: waits for gdone and adds on-tail bf16 partial
 *     sums into post-gather y.
 * Tail GPU:
 *   - gt_copy_pub_k: fused D2H link copy + system-scope gdone release.
 *   - gt_gather_pub_k / r4dchain_gt_gather_pub_k: on-tail weighted bf16 partial gather into the
 *     output plane + last-block system-scope gdone release.
 */
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "gputail_proto.h"
#include "../device/chain_kernel.h"
#include "../device/device.h"

namespace {

constexpr int kPostThreads  = 512;
constexpr int kMergeThreads = 256;
constexpr int kMergeBlocks  = rad::gt::kMergeBlocks;

__device__ __forceinline__ float gt_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t gt_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Exclusive prefix sum of `v` over the block; `*tot` receives the total sum. */
__device__ int gt_scan(int v, int* s_w, int* tot) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    int x = v;
    for (int d = 1; d < warpSize; d <<= 1) {
        const int y = __shfl_up(x, d, warpSize);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == warpSize - 1) s_w[wave] = x;
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < nw; ++w) { const int t = s_w[w]; s_w[w] = acc; acc += t; }
        s_w[32] = acc;
    }
    __syncthreads();
    const int r = x - v + s_w[wave];
    *tot = s_w[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ bool gt_in_pool(uint64_t p, const rad::gt::PeerPools& pl) {
    for (int i = 0; i < pl.n; ++i)
        if (p >= pl.lo[i] && p < pl.hi[i]) return true;
    return false;
}

__device__ __forceinline__ uint32_t gt_next_seq(uint32_t ctr) {
    const uint32_t s = ctr + 1u;
    return s == 0u ? 1u : s;
}

__device__ __forceinline__ bool gt_try_claim(rad::gt::Ctl* ctl, const uint32_t* gdone) {
    if (__hip_atomic_load(&ctl->dead, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u)
        return false;
    if (__hip_atomic_load(&ctl->in_flight, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
        if (!gdone || __hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != ctl->ctr)
            return false;
        __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    return true;
}

__device__ __forceinline__ void gt_post_body(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::gt::PeerPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as,
    const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer, int wq0,
    int wq1, int wmax, int gather_mode, rad::gt::Mailbox* box, const uint32_t* gdone,
    rad::gt::Ctl* ctl, rad::gt::HostStats* host_st) {
    constexpr int kPostLdsSlots = 2560;
    __shared__ int s_sorted[kPostLdsSlots];
    int32_t* const s_tmp = (T <= kPostLdsSlots) ? s_sorted : ctl->sorted_tmp;
    __shared__ int s_w[33];
    __shared__ int s_skip;
    const int tid = threadIdx.x;

    if (tid == 0) {
        ctl->layer = layer;
        ctl->gather_mode = gather_mode;
        s_skip = gt_try_claim(ctl, gdone) ? 0 : 1;
        if (s_skip) ctl->n_rows = 0;
    }
    __syncthreads();

    int c0 = 0, cnt = 0, peer = 0;
    uint64_t p[4] = { 0, 0, 0, 0 };
    if (tid < ne) {
        c0 = eoff[tid];
        cnt = eoff[tid + 1] - c0;
        if (cnt > 0 && map) {
            bool ok = true;
            for (int k = 0; k < 4; ++k) {
                void* const* ent = (void* const*)map[tid * 4 + k];
                if (!ent) { ok = false; break; }
                p[k] = (uint64_t)(uintptr_t)(*ent);
                if (!gt_in_pool(p[k], pools)) { ok = false; break; }
            }
            peer = ok ? 1 : 0;
        }
    }

    int n_jobs = 0;
    const int jg = gt_scan(peer, s_w, &n_jobs);

    if (s_skip) {
        /* Never let the rank GPU dereference a Tier::PeerVRAM pointer if the tail is dead: strip
         * any peer experts from eoff/sorted and latch fatal host_st->dead so the engine stops. */
        if (n_jobs == 0) return;
        for (int i = tid; i < T; i += blockDim.x) s_tmp[i] = sorted[i];
        __syncthreads();
        int vt = 0;
        const int vpre = gt_scan(peer ? 0 : cnt, s_w, &vt);
        if (tid < ne) eoff[tid] = vpre;
        if (tid == 0) {
            eoff[ne] = vt;
            __hip_atomic_store(&host_st->err_layer, (uint32_t)layer, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (cnt > 0 && !peer)
            for (int i = 0; i < cnt; ++i) sorted[vpre + i] = s_tmp[c0 + i];
        int gt_tot = 0;
        const int gpre = gt_scan(peer ? cnt : 0, s_w, &gt_tot);
        if (peer) {
            for (int i = 0; i < cnt; ++i) sorted[vt + gpre + i] = -1;
        }
        return;
    }

    if (n_jobs == 0) {
        if (tid == 0) ctl->n_rows = 0;
        return;
    }

    for (int i = tid; i < T; i += blockDim.x) s_tmp[i] = sorted[i];
    __syncthreads();

    int vt = 0, gt_tot = 0;
    const int vpre = gt_scan(peer ? 0 : cnt, s_w, &vt);
    const int gpre = gt_scan(peer ? cnt : 0, s_w, &gt_tot);

    if (tid < ne) eoff[tid] = vpre;
    if (tid == 0) eoff[ne] = vt;
    if (cnt > 0 && !peer)
        for (int i = 0; i < cnt; ++i) sorted[vpre + i] = s_tmp[c0 + i];

    const int grow0 = vt + gpre;
    if (peer) {
        box->jobs[jg] = { tid, grow0, cnt, tid & 1, p[0], p[1], p[2], p[3] };
        for (int i = 0; i < cnt; ++i) {
            const int f = s_tmp[c0 + i];
            sorted[grow0 + i] = gather_mode ? -1 : f;
            ctl->list[gpre + i] = grow0 + i;
            box->slot[gpre + i] = f;
            if (gather_mode && ew)
                box->ew[gpre + i] = ew_f32 ? ((const float*)ew)[f] : gt_bf(((const uint16_t*)ew)[f]);
        }
    }

    /* Copy the pass's activation rows (int8 codes + f32 scales) into pinned mailbox storage. */
    int8_t* const box_aq = (int8_t*)(uintptr_t)box->aq_dev;
    float* const  box_as = (float*)(uintptr_t)box->as_dev;
    const int nq = (rows * n_embd) / 16;
    for (int i = tid; i < nq; i += blockDim.x)
        ((uint4*)box_aq)[i] = ((const uint4*)aq)[i];
    for (int i = tid; i < rows * n_as; i += blockDim.x)
        box_as[i] = as[i];

    if (tid == 0) {
        ctl->n_rows      = gt_tot;
        box->layer       = layer;
        box->rows        = rows;
        box->n_embd      = n_embd;
        box->n_as        = n_as;
        box->top_k       = top_k;
        box->n_jobs      = n_jobs;
        box->n_rows      = gt_tot;
        box->gather_mode = gather_mode;
        box->ew_f32      = ew_f32;
        box->wq0         = wq0;
        box->wq1         = wq1;
        box->wmax        = wmax;
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t s = gt_next_seq(ctl->ctr);
        ctl->ctr = s;
        __hip_atomic_store(&ctl->in_flight, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&box->seq, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(kPostThreads) void gt_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::gt::PeerPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as,
    const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer, int wq0,
    int wq1, int wmax, int gather_mode, rad::gt::Mailbox* box, const uint32_t* gdone,
    rad::gt::Ctl* ctl, rad::gt::HostStats* host_st) {
    gt_post_body(eoff, sorted, T, ne, map, pools, aq, as, ew, ew_f32, rows, n_embd, n_as, top_k,
                 layer, wq0, wq1, wmax, gather_mode, box, gdone, ctl, host_st);
}

__global__ __launch_bounds__(kPostThreads) void r4dchain_gt_post_k(
    int32_t* __restrict__ eoff, int32_t* __restrict__ sorted, int T, int ne, void* const* map,
    rad::gt::PeerPools pools, const int8_t* __restrict__ aq, const float* __restrict__ as,
    const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k, int layer, int wq0,
    int wq1, int wmax, int gather_mode, rad::gt::Mailbox* box, const uint32_t* gdone,
    rad::gt::Ctl* ctl, rad::gt::HostStats* host_st) {
    rad_chain_wait();
    gt_post_body(eoff, sorted, T, ne, map, pools, aq, as, ew, ew_f32, rows, n_embd, n_as, top_k,
                 layer, wq0, wq1, wmax, gather_mode, box, gdone, ctl, host_st);
    rad_chain_done();
}

/* Shared wait helper for rank-side merge / merge_add. Block 0 spins on system-scope `gdone` with
 * a wall-clock watchdog; other blocks wait on agent-scope `verdict_seq`. */
__device__ __forceinline__ int gt_merge_wait(rad::gt::Ctl* ctl, const uint32_t* gdone,
                                             rad::gt::HostStats* host_st,
                                             unsigned long long limit) {
    const uint32_t want = ctl->ctr;
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        int ok = 1;
        if (blockIdx.x == 0) {
            const uint64_t g0 = wall_clock64();
            uint64_t g1 = g0;
            if (gdone) {
                while (__hip_atomic_load(gdone, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != want) {
                    g1 = wall_clock64();
                    if (g1 - g0 > limit) { ok = 0; break; }
                    __builtin_amdgcn_s_sleep(8);
                }
            }
            if (ok) {
                __hip_atomic_store(&ctl->in_flight, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                const unsigned long long t =
                    __hip_atomic_fetch_add(&host_st->timeouts, 1ull, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_SYSTEM) + 1ull;
                (void)t;
                __hip_atomic_store(&host_st->err_layer, (uint32_t)ctl->layer, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&host_st->wait_ticks, (unsigned long long)(g1 - g0),
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(&ctl->dead, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&host_st->dead, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            __hip_atomic_store(&ctl->verdict_ok, (uint32_t)ok, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctl->verdict_seq, want, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(&ctl->verdict_seq, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_AGENT) != want)
                __builtin_amdgcn_s_sleep(1);
            ok = (int)__hip_atomic_load(&ctl->verdict_ok, __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_AGENT);
        }
        s_ok = ok;
    }
    __syncthreads();
    __threadfence_system();
    return s_ok;
}

__device__ __forceinline__ void gt_merge_body(rad::gt::Ctl* ctl, const uint32_t* gdone,
                                              const uint16_t* plane, uint16_t* edn, int n_embd,
                                              rad::gt::HostStats* host_st,
                                              unsigned long long limit) {
    const int n_g = ctl->n_rows;
    if (n_g <= 0) return;
    if (!gt_merge_wait(ctl, gdone, host_st, limit)) return;

    const int w64 = n_embd / 4;
    for (int r = blockIdx.x; r < n_g; r += gridDim.x) {
        const int row = ctl->list[r];
        const uint64_t* src = (const uint64_t*)(plane + (size_t)r * n_embd);
        uint64_t* dst = (uint64_t*)(edn + (size_t)row * n_embd);
        for (int w = threadIdx.x; w < w64; w += blockDim.x)
            dst[w] = __hip_atomic_load(src + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ __launch_bounds__(kMergeThreads) void gt_merge_k(rad::gt::Ctl* ctl,
                                                            const uint32_t* gdone,
                                                            const uint16_t* plane, uint16_t* edn,
                                                            int n_embd,
                                                            rad::gt::HostStats* host_st,
                                                            unsigned long long limit) {
    gt_merge_body(ctl, gdone, plane, edn, n_embd, host_st, limit);
}

__global__ __launch_bounds__(kMergeThreads) void r4dchain_gt_merge_k(
    rad::gt::Ctl* ctl, const uint32_t* gdone, const uint16_t* plane, uint16_t* edn, int n_embd,
    rad::gt::HostStats* host_st, unsigned long long limit) {
    rad_chain_wait();
    gt_merge_body(ctl, gdone, plane, edn, n_embd, host_st, limit);
    rad_chain_done();
}

__device__ __forceinline__ void gt_merge_add_body(rad::gt::Ctl* ctl, const uint32_t* gdone,
                                                  const rad::gt::OutMeta* meta,
                                                  const uint16_t* plane, uint16_t* dst, int n_embd,
                                                  rad::gt::HostStats* host_st,
                                                  unsigned long long limit) {
    const int n_g = ctl->n_rows;
    if (n_g <= 0) return;
    if (!gt_merge_wait(ctl, gdone, host_st, limit) || !meta) return;

    __shared__ int s_ntok, s_tok;
    if (threadIdx.x == 0)
        s_ntok = (int)__hip_atomic_load(&meta->n_tok, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    const int n_tok = s_ntok;
    const int w4 = n_embd / 4;

    for (int u = blockIdx.x; u < n_tok; u += gridDim.x) {
        if (threadIdx.x == 0)
            s_tok = (int)__hip_atomic_load(&meta->tok[u], __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        const int t = s_tok;
        uint64_t* dst64 = (uint64_t*)(dst + (size_t)t * n_embd);
        const uint64_t* src64 = (const uint64_t*)(plane + (size_t)u * n_embd);
        for (int w = threadIdx.x; w < w4; w += blockDim.x) {
            const uint64_t sv =
                __hip_atomic_load(src64 + w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t dv = dst64[w];
            uint64_t out = 0ull;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t sb = (uint16_t)((sv >> (16 * k)) & 0xFFFFu);
                const uint16_t db = (uint16_t)((dv >> (16 * k)) & 0xFFFFu);
                const uint16_t rb = gt_f2bf(gt_bf(db) + gt_bf(sb));
                out |= (uint64_t)rb << (16 * k);
            }
            dst64[w] = out;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kMergeThreads) void gt_merge_add_k(
    rad::gt::Ctl* ctl, const uint32_t* gdone, const rad::gt::OutMeta* meta, const uint16_t* plane,
    uint16_t* dst, int n_embd, rad::gt::HostStats* host_st, unsigned long long limit) {
    gt_merge_add_body(ctl, gdone, meta, plane, dst, n_embd, host_st, limit);
}

__global__ __launch_bounds__(kMergeThreads) void r4dchain_gt_merge_add_k(
    rad::gt::Ctl* ctl, const uint32_t* gdone, const rad::gt::OutMeta* meta, const uint16_t* plane,
    uint16_t* dst, int n_embd, rad::gt::HostStats* host_st, unsigned long long limit) {
    rad_chain_wait();
    gt_merge_add_body(ctl, gdone, meta, plane, dst, n_embd, host_st, limit);
    rad_chain_done();
}

/* Tail GPU: fused D2H link copy (128 threads, 16 uint4 loads in flight = 32 KiB BDP) + system-scope
 * publish of gdone / gdone_peer. */
__global__ __launch_bounds__(128) void gt_copy_pub_k(uint4* __restrict__ dst,
                                                     const uint4* __restrict__ src, uint64_t n16,
                                                     uint32_t* gdone, uint32_t* gdone_peer,
                                                     uint32_t seq) {
    constexpr int kDepth = 16;
    uint64_t i = threadIdx.x;
    for (; i + (uint64_t)(kDepth - 1) * 128 < n16; i += (uint64_t)kDepth * 128) {
        uint4 v[kDepth];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) v[k] = src[i + (uint64_t)k * 128];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) dst[i + (uint64_t)k * 128] = v[k];
    }
    if (i < n16) {
        uint4 v[kDepth];
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const uint64_t j = i + (uint64_t)k * 128;
            v[k] = src[j < n16 ? j : n16 - 1];
        }
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            const uint64_t j = i + (uint64_t)k * 128;
            if (j < n16) dst[j] = v[k];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gdone_peer)
            __hip_atomic_store(gdone_peer, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (gdone)
            __hip_atomic_store(gdone, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* Tail GPU: on-tail weighted top-k partial gather in native bf16 + last-block system-scope gdone
 * publish. Reduces y_out [ng, n_embd] into n_tok per-token bf16 partial sums directly into plane. */
__device__ __forceinline__ void gt_gather_pub_body(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd, uint32_t* done_cnt, uint32_t* gdone,
    uint32_t* gdone_peer, uint32_t seq) {
    constexpr int kMaxSlots = 32;
    __shared__ uint16_t s_ridx[kMaxSlots];
    __shared__ float    s_w[kMaxSlots];
    const int tid = threadIdx.x;

    for (int u = blockIdx.x; u < n_tok; u += gridDim.x) {
        const int p0 = tok_off[u];
        const int p1 = tok_off[u + 1];
        const int cnt = p1 - p0;
        const int cached = cnt <= kMaxSlots ? cnt : 0;
        if (tid < cached) {
            s_ridx[tid] = tok_ridx[p0 + tid];
            s_w[tid] = tok_w[p0 + tid];
        }
        __syncthreads();

        uint16_t* dst = plane + (size_t)u * n_embd;
        for (int c = tid * 8; c < n_embd; c += 128 * 8) {
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (int k = 0; k < cnt; ++k) {
                const int r = cached ? (int)s_ridx[k] : (int)tok_ridx[p0 + k];
                const float w = cached ? s_w[k] : tok_w[p0 + k];
                const uint4 v = *(const uint4*)(y_out + (size_t)r * n_embd + c);
                const uint32_t d[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a[2 * q]     += w * gt_bf((uint16_t)(d[q] & 0xFFFFu));
                    a[2 * q + 1] += w * gt_bf((uint16_t)(d[q] >> 16));
                }
            }
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint16_t lo = gt_f2bf(a[2 * q]);
                const uint16_t hi = gt_f2bf(a[2 * q + 1]);
                o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *(uint4*)(dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    }

    __threadfence_system();
    __syncthreads();
    if ((gdone || gdone_peer) && tid == 0) {
        if (gridDim.x == 1) {
            if (gdone_peer)
                __hip_atomic_store(gdone_peer, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (gdone)
                __hip_atomic_store(gdone, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
            const unsigned prev =
                __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == gridDim.x) {
                __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (gdone_peer)
                    __hip_atomic_store(gdone_peer, seq, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                if (gdone)
                    __hip_atomic_store(gdone, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

__global__ __launch_bounds__(128) void gt_gather_pub_k(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd, uint32_t* done_cnt, uint32_t* gdone,
    uint32_t* gdone_peer, uint32_t seq) {
    gt_gather_pub_body(plane, y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd, done_cnt, gdone,
                       gdone_peer, seq);
}

__global__ __launch_bounds__(128) void r4dchain_gt_gather_pub_k(
    uint16_t* __restrict__ plane, const uint16_t* __restrict__ y_out,
    const int32_t* __restrict__ tok_off, const uint16_t* __restrict__ tok_ridx,
    const float* __restrict__ tok_w, int n_tok, int n_embd, uint32_t* done_cnt, uint32_t* gdone,
    uint32_t* gdone_peer, uint32_t seq) {
    rad_chain_wait();
    gt_gather_pub_body(plane, y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd, done_cnt, gdone,
                       gdone_peer, seq);
    rad_chain_done();
}

}  /* namespace */

extern "C" int rad_gt_post_launch(int32_t* eoff, int32_t* sorted, int T, int ne, void* const* map,
                                  rad::gt::PeerPools pools, const int8_t* aq, const float* as,
                                  const void* ew, int ew_f32, int rows, int n_embd, int n_as,
                                  int top_k, int layer, int wq0, int wq1, int wmax,
                                  int gather_mode, rad::gt::Mailbox* box, const uint32_t* gdone,
                                  rad::gt::Ctl* ctl, rad::gt::HostStats* host_st, void* stream) {
    if (T <= 0 || T > rad::kGpuTailTileSlots || ne <= 0 || ne > rad::kGpuTailMaxNe ||
        rows <= 0 || rows > rad::kGpuTailTileRows || n_embd <= 0 || (n_embd % 16) != 0 ||
        n_embd > rad::kGpuTailMaxEmbd)
        return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream,
                           eoff, sorted, T, ne, map, pools, aq, as, ew, ew_f32, rows, n_embd, n_as,
                           top_k, layer, wq0, wq1, wmax, gather_mode, box, gdone, ctl, host_st);
    else
        hipLaunchKernelGGL(gt_post_k, dim3(1), dim3(kPostThreads), 0, (hipStream_t)stream,
                           eoff, sorted, T, ne, map, pools, aq, as, ew, ew_f32, rows, n_embd, n_as,
                           top_k, layer, wq0, wq1, wmax, gather_mode, box, gdone, ctl, host_st);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_copy_pub(void* dst, const void* src, uint64_t bytes, uint32_t* gdone,
                               uint32_t* gdone_peer, uint32_t seq, void* stream) {
    if (((uintptr_t)dst | (uintptr_t)src | (uintptr_t)bytes) & 15u) return -1;
    hipLaunchKernelGGL(gt_copy_pub_k, dim3(1), dim3(128), 0, (hipStream_t)stream, (uint4*)dst,
                       (const uint4*)src, bytes / 16, gdone, gdone_peer, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_gather_pub(uint16_t* plane, const uint16_t* y_out, const int32_t* tok_off,
                                 const uint16_t* tok_ridx, const float* tok_w, int n_tok,
                                 int n_embd, uint32_t* done_cnt, uint32_t* gdone,
                                 uint32_t* gdone_peer, uint32_t seq, void* stream) {
    if (n_tok <= 0 || n_embd <= 0 || (n_embd % 8) != 0 || n_embd > rad::kGpuTailMaxEmbd) return -1;
    const int cap = n_tok <= 16 ? n_tok : 32;
    const unsigned blocks = (unsigned)(n_tok < cap ? n_tok : cap);
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_gather_pub_k, dim3(blocks), dim3(128), 0,
                           (hipStream_t)stream, plane, y_out, tok_off, tok_ridx, tok_w, n_tok,
                           n_embd, done_cnt, gdone, gdone_peer, seq);
    else
        hipLaunchKernelGGL(gt_gather_pub_k, dim3(blocks), dim3(128), 0, (hipStream_t)stream, plane,
                           y_out, tok_off, tok_ridx, tok_w, n_tok, n_embd, done_cnt, gdone,
                           gdone_peer, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_merge_launch(rad::gt::Ctl* ctl, const uint32_t* gdone, const uint16_t* plane,
                                   uint16_t* edn, int n_embd, rad::gt::HostStats* host_st,
                                   unsigned long long limit, void* stream) {
    if (n_embd <= 0 || (n_embd % 4) != 0 || n_embd > rad::kGpuTailMaxEmbd) return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_merge_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, gdone, plane, edn, n_embd, host_st, limit);
    else
        hipLaunchKernelGGL(gt_merge_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, gdone, plane, edn, n_embd, host_st, limit);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_gt_merge_add_launch(rad::gt::Ctl* ctl, const uint32_t* gdone,
                                       const rad::gt::OutMeta* meta, const uint16_t* plane,
                                       uint16_t* dst, int n_embd, rad::gt::HostStats* host_st,
                                       unsigned long long limit, void* stream) {
    if (n_embd <= 0 || (n_embd % 4) != 0 || n_embd > rad::kGpuTailMaxEmbd) return -1;
    if (rad_dev_chain_enabled())
        hipLaunchKernelGGL(r4dchain_gt_merge_add_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, gdone, meta, plane, dst, n_embd, host_st,
                           limit);
    else
        hipLaunchKernelGGL(gt_merge_add_k, dim3(kMergeBlocks), dim3(kMergeThreads), 0,
                           (hipStream_t)stream, ctl, gdone, meta, plane, dst, n_embd, host_st,
                           limit);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
