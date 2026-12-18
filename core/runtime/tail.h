/* tail.h -- modular off-rank expert tail backend seam.
 *
 * Routed MoE layers (arch/common/rad_block_moe_q.h) interact with off-rank expert execution
 * solely through Ctx's tail entry points. CpuTail (cputail.h) remains untouched for host-pool
 * CPU execution; additional backends (e.g. GpuTail for Tier::PeerVRAM) attach behind ExpertTail
 * without coupling core placement, core paging, or MoeQ to backend internals.
 */
#pragma once
#include "rad_runtime.h"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace rad {

/* Shared geometry and tile bounds for the off-rank GPU tail backend (Tier::PeerVRAM). */
constexpr int32_t kGpuTailMaxNe     = 512;
constexpr int32_t kGpuTailMaxEmbd   = 8192;
constexpr int32_t kGpuTailMaxFf     = 4096;
constexpr int32_t kGpuTailTileRows  = 2048;
constexpr int32_t kGpuTailTileSlots = 16384;

/* Parse a --gpu-tail specification ("0" or comma list "2,3") for `rank`.
 * Returns the device ordinal, or -1 if empty / out of range / invalid. */
inline int tail_device_of(const std::string& spec, int rank) {
    if (spec.empty() || rank < 0) return -1;
    size_t pos = 0;
    int idx = 0;
    while (pos <= spec.size()) {
        size_t end = spec.find(',', pos);
        if (end == std::string::npos) end = spec.size();
        if (idx == rank || (spec.find(',') == std::string::npos && rank == 0)) {
            if (end <= pos) return -1;
            const std::string tok = spec.substr(pos, end - pos);
            char* ep = nullptr;
            const long v = std::strtol(tok.c_str(), &ep, 10);
            if (!ep || *ep != '\0' || v < 0 || v > 63) return -1;
            return (int)v;
        }
        if (end == spec.size()) break;
        pos = end + 1;
        ++idx;
    }
    return -1;
}

class Ctx;

/* Tile bounds a tail backend accepts for one routed layer pass. */
struct TailTile {
    int  max_rows = 0;
    int  max_slots = 0;
    bool gather_merge = false;   /* supports ct_mode=2 partial-gather merge_add after op_gather */
};

/* Live telemetry snapshot for Prometheus /metrics and /stats. */
struct TailMetrics {
    bool        on = false;
    int         dev = -1;
    std::string arch;
    int64_t     experts = 0;
    int64_t     slab_bytes = 0;
    uint64_t    passes = 0;
    uint64_t    expert_runs = 0;
    uint64_t    rows = 0;
    uint64_t    pads = 0;
    uint64_t    empty = 0;
    uint64_t    failed = 0;
    uint64_t    bytes_read = 0;
    uint64_t    act_bytes = 0;
    uint64_t    busy_ns = 0;
    uint64_t    wait_ns = 0;
};

/* Abstract off-rank expert execution backend attached to one rank's Ctx. */
class ExpertTail {
public:
    virtual ~ExpertTail() = default;

    virtual const char* name() const = 0;
    /* Peer device index, or -1 if host/CPU-backed. */
    virtual int  device() const { return -1; }
    virtual bool serves(int32_t layer) const = 0;
    virtual TailTile tile() const = 0;

    /* Post a layer's routed pass to the backend. Returns:
     *   0  not posted (rank card executes every routed expert)
     *   1  posted; caller must follow down GEMM with merge(edn, n_embd)
     *   2  posted with on-tail partial gather; caller must follow op_gather with
     *      merge_add(y, n_embd, r0, rows) */
    virtual int  post(Ctx& ctx, const RadCpuTail& d) = 0;
    virtual int  merge(Ctx& ctx, rad_buf edn, int64_t n_embd) = 0;
    virtual int  merge_add(Ctx& ctx, rad_buf y, int64_t n_embd, int64_t r0, int64_t rows) {
        (void)ctx; (void)y; (void)n_embd; (void)r0; (void)rows;
        return RAD_OK;
    }

    virtual void kick() {}
    virtual void idle() {}
    virtual int  quiesce() { return RAD_OK; }
    virtual void poll(Ctx& ctx) { (void)ctx; }
    virtual TailMetrics snapshot() const { return TailMetrics{}; }
    virtual void close() = 0;
};

}  /* namespace rad */
