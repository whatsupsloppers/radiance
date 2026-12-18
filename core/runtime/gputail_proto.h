/* gputail_proto.h -- host/device POD protocol shared by gputail.cpp and gputail.hip. */
#pragma once
#include "runtime/tail.h"

#include <cstdint>

namespace rad {
namespace gt {

constexpr int kMaxPeerPools = 8;
constexpr int kMergeBlocks  = 32;

/* Virtual address ranges of Tier::PeerVRAM on the tail GPU (from Mover::peer_ranges). */
struct PeerPools {
    uint64_t lo[kMaxPeerPools];
    uint64_t hi[kMaxPeerPools];
    int32_t  n;
    int32_t  pad;
};

/* One routed expert whose live wtab pointers lie in Tier::PeerVRAM for this pass. */
struct Job {
    int32_t  expert;
    int32_t  row0;     /* destination start row in rank edn (merge mode) or packed tail order */
    int32_t  n;        /* routed slot count for this expert */
    int32_t  cls;      /* parity class (expert & 1) */
    uint64_t w_gu;
    uint64_t w_gus;
    uint64_t w_dn;
    uint64_t w_dns;
};

/* Pinned host-mapped mailbox written by rank GPU (gt_post_k) and consumed by tail worker.
 * Variable-sized activation buffers (aq, as) are allocated right behind the struct sized to the
 * model's max_rows * max_n_embd. */
struct alignas(64) Mailbox {
    volatile uint32_t seq;
    int32_t           layer;
    int32_t           rows;
    int32_t           n_embd;
    int32_t           n_as;
    int32_t           top_k;
    int32_t           n_jobs;
    int32_t           n_rows;
    int32_t           gather_mode;
    int32_t           ew_f32;
    int32_t           wq0;
    int32_t           wq1;
    int32_t           wmax;
    int32_t           pad_;
    uint64_t          aq_dev;   /* device-visible pointer to int8 activation codes */
    uint64_t          as_dev;   /* device-visible pointer to f32 activation scales */
    Job               jobs[kGpuTailMaxNe];
    int32_t           slot[kGpuTailTileSlots];
    float             ew[kGpuTailTileSlots];
};

/* Token index table for on-tail partial gather (gather_mode == 1). */
struct alignas(64) OutMeta {
    uint32_t n_tok;
    int32_t  tok[kGpuTailTileRows];
};

/* Rank-GPU VRAM control state (one per GpuTail instance). */
struct alignas(64) Ctl {
    uint32_t ctr;
    uint32_t in_flight;
    uint32_t dead;
    uint32_t verdict_seq;
    uint32_t verdict_ok;
    int32_t  layer;
    int32_t  n_rows;
    int32_t  gather_mode;
    int32_t  list[kGpuTailTileSlots];
    int32_t  sorted_tmp[kGpuTailTileSlots];
};

/* Host-polled error & watchdog diagnostics (pinned host-mapped). */
struct alignas(64) HostStats {
    volatile uint32_t dead;
    volatile uint32_t err_layer;
    volatile uint64_t timeouts;
    volatile uint64_t wait_ticks;
};

}  /* namespace gt */
}  /* namespace rad */

extern "C" {

int rad_gt_post_launch(int32_t* eoff, int32_t* sorted, int T, int ne, void* const* map,
                       rad::gt::PeerPools pools, const int8_t* aq, const float* as,
                       const void* ew, int ew_f32, int rows, int n_embd, int n_as, int top_k,
                       int layer, int wq0, int wq1, int wmax, int gather_mode,
                       rad::gt::Mailbox* box, const uint32_t* gdone, rad::gt::Ctl* ctl,
                       rad::gt::HostStats* host_st, void* stream);

int rad_gt_copy_pub(void* dst, const void* src, uint64_t bytes, uint32_t* gdone,
                    uint32_t* gdone_peer, uint32_t seq, void* stream);

int rad_gt_gather_pub(uint16_t* plane, const uint16_t* y_out, const int32_t* tok_off,
                      const uint16_t* tok_ridx, const float* tok_w, int n_tok, int n_embd,
                      uint32_t* done_cnt, uint32_t* gdone, uint32_t* gdone_peer, uint32_t seq,
                      void* stream);

int rad_gt_merge_launch(rad::gt::Ctl* ctl, const uint32_t* gdone, const uint16_t* plane,
                        uint16_t* edn, int n_embd, rad::gt::HostStats* host_st,
                        unsigned long long limit, void* stream);

int rad_gt_merge_add_launch(rad::gt::Ctl* ctl, const uint32_t* gdone,
                            const rad::gt::OutMeta* meta, const uint16_t* plane, uint16_t* dst,
                            int n_embd, rad::gt::HostStats* host_st, unsigned long long limit,
                            void* stream);

}  /* extern "C" */
