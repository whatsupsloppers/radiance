/* gputail.cpp -- off-rank GPU expert tail backend (Tier::PeerVRAM) behind ExpertTail.
 *
 * Design:
 *   - Weights live in Tier::PeerVRAM, allocated by Mover and loaded by Engine::load_weights.
 *     This backend owns zero weight slabs and zero weight loaders.
 *   - On each routed MoE layer pass, rank-side `gt_post_k` checks live wtab pointers against
 *     `Mover::peer_ranges()`. Experts currently on Tier::PeerVRAM are removed from rank eoff/sorted
 *     and posted to the pinned Mailbox with their live peer pointers; experts dynamically promoted
 *     to rank Tier::VRAM stay on the rank card without invalidating recorded passes.
 *   - The per-rank worker thread on `tail_device` packs the pass prefix into one H2D transfer
 *     (or reads pinned memory directly for small decode passes), dispatches `moe_gemm_q_gated` /
 *     `moe_gemm_q` + `gated_had_quant_i8g` + `moe_gemm_q` strictly through `Registry`, reduces
 *     weighted outputs in native bf16 (`gt_gather_pub_k`) or bulk-copies (`gt_copy_pub_k`), and
 *     publishes `gdone` at system scope for rank-side `gt_merge_add_k` / `gt_merge_k`.
 */
#include "runtime/gputail.h"
#include "runtime/gputail_proto.h"

#include "device/device.h"
#include "format/tunecache.h"
#include "place/mover.h"
#include "place/planner.h"
#include "plugin/registry.h"
#include "rad_internal.h"
#include "runtime/ctx.h"

#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !RAD_HAVE_HIP
extern "C" {
int rad_gt_post_launch(int32_t*, int32_t*, int, int, void* const*, rad::gt::PeerPools,
                       const int8_t*, const float*, const void*, int, int, int, int, int, int, int,
                       int, int, int, rad::gt::Mailbox*, const uint32_t*, rad::gt::Ctl*,
                       rad::gt::HostStats*, void*) { return -1; }
int rad_gt_copy_pub(void*, const void*, uint64_t, uint32_t*, uint32_t*, uint32_t, void*) {
    return -1;
}
int rad_gt_gather_pub(uint16_t*, const uint16_t*, const int32_t*, const uint16_t*, const float*,
                      int, int, uint32_t*, uint32_t*, uint32_t*, uint32_t, void*) { return -1; }
int rad_gt_merge_launch(rad::gt::Ctl*, const uint32_t*, const uint16_t*, uint16_t*, int,
                        rad::gt::HostStats*, unsigned long long, void*) { return -1; }
int rad_gt_merge_add_launch(rad::gt::Ctl*, const uint32_t*, const rad::gt::OutMeta*,
                            const uint16_t*, uint16_t*, int, rad::gt::HostStats*,
                            unsigned long long, void*) { return -1; }
}
#endif

namespace rad {
namespace {

constexpr int64_t kPackAlign = 256;

static inline int64_t gt_align(int64_t n, int64_t a = kPackAlign) {
    return (n + a - 1) & ~(a - 1);
}

static inline void gt_pause() {
#if defined(__x86_64__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

static inline void gt_sfence() {
#if defined(__x86_64__)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

static inline void gt_futex_wait(std::atomic<uint32_t>* addr, uint32_t val, int64_t timeout_ms) {
    struct timespec ts{};
    ts.tv_sec = timeout_ms / 1000;
    ts.tv_nsec = (timeout_ms % 1000) * 1000000LL;
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, val, &ts, nullptr, 0);
}

static inline void gt_futex_wake(std::atomic<uint32_t>* addr) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr,
            nullptr, 0);
}

#if defined(__x86_64__)
static bool gt_have_mwaitx() {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (__get_cpuid_max(0x80000000u, nullptr) < 0x80000001u) return false;
        __cpuid(0x80000001u, a, b, c, d);
        return (c & (1u << 29)) != 0;
    }();
    return ok;
}

static bool gt_have_waitpkg() {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (__get_cpuid_max(0, nullptr) < 7u) return false;
        __cpuid_count(7u, 0u, a, b, c, d);
        return (c & (1u << 5)) != 0;
    }();
    return ok;
}

static inline void gt_mwaitx_nap(const volatile uint32_t* line) {
    const uint32_t prev = __atomic_load_n(line, __ATOMIC_ACQUIRE);
    asm volatile("monitorx" :: "a"(line), "c"(0u), "d"(0u) : "memory");
    if (__atomic_load_n(line, __ATOMIC_ACQUIRE) == prev) {
        const uint32_t ticks = 150000u; /* ~40 us on a ~3.5 GHz TSC */
        asm volatile("mwaitx" :: "a"(0u), "b"(ticks), "c"(2u) : "memory");
    }
}

static inline void gt_umwait_nap(const volatile uint32_t* line) {
    const uint32_t prev = __atomic_load_n(line, __ATOMIC_ACQUIRE);
    asm volatile(".byte 0xf3, 0x0f, 0xae, 0xf0" :: "a"(line) : "memory"); /* umonitor eax */
    if (__atomic_load_n(line, __ATOMIC_ACQUIRE) == prev) {
        const uint64_t deadline = __rdtsc() + 150000ull;
        const uint32_t lo = (uint32_t)deadline, hi = (uint32_t)(deadline >> 32);
        asm volatile(".byte 0xf2, 0x0f, 0xae, 0xf1" :: "a"(lo), "d"(hi), "c"(1u) : "memory");
    }
}
#endif

static inline float gt_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint16_t gt_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Bucket live compact expert count to at most 16 cached kernel instances per layer geometry. */
static inline int64_t gt_ne_bucket(int64_t nl, int64_t n_reg) {
    static constexpr int64_t kBuckets[] = {
        1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512
    };
    for (int64_t b : kBuckets) {
        if (b >= nl) return std::min(b, n_reg);
    }
    return n_reg;
}

static inline RadTensor gt_t1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}

static inline RadTensor gt_t2(void* p, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1;
    return t;
}

static inline RadTensor gt_wtab(void* p, uint32_t dt, int64_t ne, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = 3;
    t.shape[0] = ne; t.shape[1] = r; t.shape[2] = c;
    t.stride[0] = 0; t.stride[1] = c; t.stride[2] = 1;
    return t;
}

/* Extract the ordered per-expert code and scale weight handles for a 2-parity moe_gemm_q op. */
static bool gt_extract_op_weights(const Program& prog, const OpInfo& op, int64_t n_reg,
                                  std::vector<rad_weight>* codes,
                                  std::vector<rad_weight>* scales) {
    codes->assign((size_t)n_reg, 0);
    scales->assign((size_t)n_reg, 0);
    int64_t c0 = 0, s0 = 0, c1 = 0, s1 = 0;
    for (size_t k = 0; k < op.weights.size() && k < op.weight_opd.size(); ++k) {
        const rad_weight wid = op.weights[k];
        if (!wid || (size_t)wid >= prog.weights.size()) return false;
        const int32_t opd = op.weight_opd[k];
        int64_t e = -1;
        if (opd == 2)      { e = 2 * c0++; if (e < n_reg) (*codes)[(size_t)e] = wid; }
        else if (opd == 3) { e = 2 * s0++; if (e < n_reg) (*scales)[(size_t)e] = wid; }
        else if (opd == 6) { e = 2 * c1++ + 1; if (e < n_reg) (*codes)[(size_t)e] = wid; }
        else if (opd == 7) { e = 2 * s1++ + 1; if (e < n_reg) (*scales)[(size_t)e] = wid; }
        else return false;
        if (e < 0 || e >= n_reg) return false;
    }
    for (int64_t e = 0; e < n_reg; ++e)
        if (!(*codes)[(size_t)e] || !(*scales)[(size_t)e]) return false;
    return true;
}

/* Layout compatibility filter matching Ctx::check_layout for a weight operand. */
static Registry::RowFilter gt_layout_filter(const Program& prog, const OpInfo& op) {
    return [&prog, &op](const KernelRow& row, const Geometry& g) -> std::string {
        const RadKernelInfo* ki = row.info;
        if (!ki) return "null kernel info";
        for (size_t k = 0; k < op.weights.size() && k < op.weight_opd.size(); ++k) {
            const rad_weight wid = op.weights[k];
            if (!wid || (size_t)wid >= prog.weights.size()) continue;
            const WeightInfo& w = prog.weights[(size_t)wid];
            const int opd = op.weight_opd[k];
            RadLayout L{};
            RadTensor t[RAD_ENC_MAX_PLANES];
            weight_planes(w, t);
            const int st = ki->layout ? ki->layout(g.params(), g.n_params(), opd, &w.enc, w.sel, t,
                                                   w.n_sel, &L)
                                      : RAD_E_UNSUPPORTED;
            if (st != RAD_LAYOUT_ANY) {
                const std::string tag = st == RAD_OK ? (L.tag && *L.tag ? L.tag : ki->name)
                                                     : std::string();
                if ((st < 0 && st != RAD_E_UNSUPPORTED) || tag != w.layout_tag)
                    return "layout mismatch on " + w.name;
            }
            while (k + 1 < op.weight_opd.size() && op.weight_opd[k + 1] == opd) ++k;
        }
        return std::string();
    };
}

struct GtKernelInst {
    Resolved r;
    int64_t  scratch_bytes = 0;
};

struct GtBucketKernels {
    std::vector<Band> gu_bands;
    std::vector<Band> dn_bands;
    std::vector<GtKernelInst> gu_inst;
    std::vector<GtKernelInst> dn_inst;
    bool ready = false;
};

struct GtPack {
    int64_t codes = 0, scales = 0, offs = 0, sorted = 0;
    int64_t tab[4] = {};
    int64_t tok_off = 0, tok_ridx = 0, tok_w = 0;
    int64_t total = 0;
};

static GtPack gt_pack_layout(int64_t n_act_rows, int64_t n_embd, int64_t nas, int64_t ne_eff,
                             int64_t T, int64_t n_tok_g, int64_t ng, bool gather_mode) {
    GtPack p{};
    int64_t o = 0;
    p.codes  = o; o = gt_align(o + n_act_rows * n_embd);
    p.scales = o; o = gt_align(o + n_act_rows * nas * 4);
    p.offs   = o; o = gt_align(o + (ne_eff + 1) * 4);
    p.sorted = o; o = gt_align(o + T * 4);
    for (int k = 0; k < 4; ++k) {
        p.tab[k] = o;
        o = gt_align(o + ne_eff * 8);
    }
    if (gather_mode) {
        p.tok_off  = o; o = gt_align(o + (n_tok_g + 1) * 4);
        p.tok_ridx = o; o = gt_align(o + ng * 2);
        p.tok_w    = o; o = gt_align(o + ng * 4);
    }
    p.total = o;
    return p;
}

struct GtLayer {
    bool        eligible = false;
    bool        has_peer = false;
    bool        bound_wtab = false;
    int32_t     layer = -1;
    int64_t     n_reg = 0;
    int64_t     top_k = 0;
    int64_t     n_embd = 0;
    int64_t     wq0 = 0, wq1 = 0, wmax = 0;
    int64_t     a_group = 128, q_group = 128;
    int64_t     gu_N0 = 0, gu_N1 = 0, dn_K0 = 0, dn_K1 = 0;
    std::string gu_dtype, dn_dtype, q_act;
    bool        gu_gated = false;
    bool        gu_token = false;
    uint32_t    dt4[4] = {};
    int64_t     sh4[4][2] = {};
    int64_t     bytes_per_expert = 0;
    const OpInfo* gu_op = nullptr;
    const OpInfo* dn_op = nullptr;
    const OpInfo* q_op = nullptr;
    std::vector<rad_weight> parts;     /* 4 * n_reg: gu, gus, dn, dns */
    std::vector<int32_t>    wtab_slots;/* Ctx weight-table slots refreshed before gt_post_k */
    void**                  map_host = nullptr; /* Pass 2+ pinned host-mapped wtab pointer array */
    void**                  map_dev  = nullptr; /* rank-GPU view of map_host */
    void**                  init_map_dev = nullptr; /* Pass 1 pointer array (never races Pass 2) */
    std::string             geom_key;
};

class GpuTail final : public ExpertTail {
public:
    explicit GpuTail(const GpuTailConfig& cfg) : cfg_(cfg) {}
    ~GpuTail() override { close(); }

    bool open();

    const char* name() const override { return "gpu_tail"; }
    int  device() const override { return tail_dev_; }
    bool serves(int32_t layer) const override {
        return !closed_ && layer >= 0 && (size_t)layer < layers_.size() &&
               layers_[(size_t)layer].has_peer;
    }
    TailTile tile() const override {
        return TailTile{ kGpuTailTileRows, kGpuTailTileSlots, /*gather_merge=*/true };
    }

    int  post(Ctx& ctx, const RadCpuTail& d) override;
    int  merge(Ctx& ctx, rad_buf edn, int64_t n_embd) override;
    int  merge_add(Ctx& ctx, rad_buf y, int64_t n_embd, int64_t r0, int64_t rows) override;
    void kick() override;
    void idle() override;
    int  quiesce() override;
    void poll(Ctx& ctx) override;
    TailMetrics snapshot() const override;
    void close() override;

private:
    bool ensure_scratch(int64_t sb);
    void signal_gdone_host(uint32_t seq);
    int launch_inst(const GtKernelInst& k, RadTensor* t, int n_t);
    GtBucketKernels* get_bucket(const GtLayer& L, int64_t ne_eff);
    GtKernelInst* get_quant(const GtLayer& L, int64_t T);
    int run_pass();
    void worker_loop();

    GpuTailConfig cfg_;
    int rank_ = 0, world_ = 1, rank_dev_ = -1, tail_dev_ = -1, tail_wgp_ = 0;
    std::string tail_arch_;
    bool check_ = false;
    bool closed_ = true;
    int64_t peer_experts_ = 0;
    int64_t peer_slab_bytes_ = 0;
    int64_t max_embd_ = 0, max_wmax_ = 0, max_nas_ = 0;
    bool any_ungated_ = false;

    std::unique_ptr<Registry> tail_reg_;
    std::vector<GtLayer> layers_;
    gt::PeerPools pools_{};

    /* Kernel caches (accessed only by the single worker thread after open()). */
    std::unordered_map<std::string, GtBucketKernels> bucket_cache_;
    std::unordered_map<std::string, std::vector<Band>> q_bands_;
    std::unordered_map<std::string, std::vector<GtKernelInst>> q_inst_;

    /* Rank-GPU allocations. */
    gt::Ctl*  ctl_ = nullptr;
    void**    map_pool_host_ = nullptr;  /* pinned host-mapped live wtab pointer arrays */
    void**    map_pool_dev_  = nullptr;  /* rank-GPU view of map_pool_host_ */
    void**    init_ptrs_host_ = nullptr; /* pinned host-mapped Pass-1 pointer mirror */
    void**    init_ptrs_dev_  = nullptr;
    uint16_t* p2p_plane_ = nullptr;      /* rank-VRAM P2P output plane (null when P2P off) */
    uint32_t* p2p_gdone_ = nullptr;      /* rank-VRAM P2P gdone word (null when P2P off) */

    /* Pinned host-mapped shared structures (visible to host, rank GPU, tail GPU). */
    gt::Mailbox*   box_host_ = nullptr;
    gt::Mailbox*   box_dev_  = nullptr;
    int8_t*        aq_host_  = nullptr;
    float*         as_host_  = nullptr;
    uint32_t*      gdone_host_ = nullptr;
    uint32_t*      gdone_dev_  = nullptr;
    gt::OutMeta*   meta_host_ = nullptr;
    gt::OutMeta*   meta_dev_  = nullptr;
    uint16_t*      plane_host_ = nullptr;
    uint16_t*      plane_dev_  = nullptr;
    uint8_t*       stage_host_ = nullptr;
    uint8_t*       stage_dev_  = nullptr;
    int64_t        stage_cap_  = 0;
    gt::HostStats* hst_host_ = nullptr;
    gt::HostStats* hst_dev_  = nullptr;

    /* Tail-GPU allocations and stream. */
    RadStream tail_stream_ = nullptr;
    uint64_t  d_act_ = 0, d_egu_ = 0, d_qq_ = 0, d_qs_ = 0, d_yout_ = 0;
    uint32_t* d_done_cnt_ = nullptr;
    uint64_t  d_scratch_ = 0;
    int64_t   d_scratch_cap_ = 0;
    unsigned long long watchdog_limit_ = 0;

    /* Worker thread & host-side staging scratch. */
    std::thread           worker_;
    std::mutex            pass_mu_;
    std::atomic<int>      stop_{ 0 };
    std::atomic<int>      eng_idle_{ 0 };
    std::atomic<uint64_t> idle_since_ns_{ 0 };
    std::atomic<uint32_t> kick_{ 0 };
    std::atomic<int>      sleeping_{ 0 };
    bool                  dead_reported_ = false;
    uint64_t              check_passes_ = 0;
    double                check_max_abs_ = 0.0;

    std::vector<gt::Job>  jobs_l_;
    std::vector<int32_t>  slot_l_;
    std::vector<float>    ew_l_;
    std::vector<uint32_t> tok_seen_;
    std::vector<int32_t>  tok_map_;
    std::vector<int32_t>  tok_cnt_;
    std::vector<int32_t>  tok_cur_;
    uint32_t              tok_gen_ = 0;

    /* Live atomic telemetry for /metrics and /stats. */
    struct LiveCounters {
        std::atomic<uint64_t> passes{ 0 };
        std::atomic<uint64_t> expert_runs{ 0 };
        std::atomic<uint64_t> rows{ 0 };
        std::atomic<uint64_t> pads{ 0 };
        std::atomic<uint64_t> empty{ 0 };
        std::atomic<uint64_t> failed{ 0 };
        std::atomic<uint64_t> bytes_read{ 0 };
        std::atomic<uint64_t> act_bytes{ 0 };
        std::atomic<uint64_t> busy_ns{ 0 };
        std::atomic<uint64_t> wait_ns{ 0 };
    } live_;
};

bool GpuTail::open() {
    if (!cfg_.program || !cfg_.plan || !cfg_.mover || !cfg_.base_registry ||
        cfg_.rank_device < 0 || cfg_.tail_device < 0)
        return false;

    rank_ = cfg_.rank;
    world_ = cfg_.world_size;
    rank_dev_ = cfg_.rank_device;
    tail_dev_ = cfg_.tail_device;
    check_ = cfg_.check;

    /* Fetch Tier::PeerVRAM address ranges from Mover. */
    pools_ = gt::PeerPools{};
    uint64_t dummy_st[gt::kMaxPeerPools] = {};
    pools_.n = cfg_.mover->peer_ranges(pools_.lo, pools_.hi, dummy_st, gt::kMaxPeerPools);
    if (pools_.n <= 0) return false;
    peer_slab_bytes_ = cfg_.mover->peer_total_bytes();

    RadDeviceProps tp{};
    if (rad_dev_props(tail_dev_, &tp) < 0 || tp.is_host_backend || tp.vram_bytes <= 0) {
        RAD_WARN("rank %d: gpu tail: card %d is unusable: %s", rank_, tail_dev_,
                 rad_dev_last_error());
        return false;
    }
    tail_arch_ = tp.arch;
    tail_wgp_ = tp.n_cu;

    /* Shared Registry filtered to the tail device (strictly through kernel plugin ABI). */
    tail_reg_ = cfg_.base_registry->share();
    if (cfg_.plugin_options) tail_reg_->set_plugin_options(cfg_.plugin_options);
    tail_reg_->set_code_device(tail_dev_);

    /* Count PeerVRAM units per layer. */
    const Program& P = *cfg_.program;
    const Plan& plan = *cfg_.plan;
    int32_t max_layer = -1;
    for (const MoveUnit& mu : plan.units)
        if (mu.tier == Tier::PeerVRAM && mu.layer >= 0)
            max_layer = std::max(max_layer, mu.layer);
    if (max_layer < 0) return false;

    layers_.assign((size_t)(max_layer + 1), GtLayer{});
    for (const MoveUnit& mu : plan.units) {
        if (mu.tier == Tier::PeerVRAM && mu.layer >= 0 && (size_t)mu.layer < layers_.size()) {
            layers_[(size_t)mu.layer].has_peer = true;
            ++peer_experts_;
        }
    }

    /* Extract paired moe_gemm_q (gu + dn) and gated_had_quant_i8g per PeerVRAM layer. */
    for (const OpInfo& op : P.ops) {
        if (op.lora_declined || op.optional_declined || op.weights.empty()) continue;
        const rad_weight w0 = op.weights[0];
        if (!w0 || (size_t)w0 >= P.weights.size()) continue;
        const WeightInfo& wi = P.weights[(size_t)w0];
        const int32_t l = wi.decl.group.layer;
        if (l < 0 || (size_t)l >= layers_.size() || !layers_[(size_t)l].has_peer) continue;
        if (op.op != "moe_gemm_q" || wi.decl.access != RAD_ACCESS_CONDITIONAL) continue;
        long long parts = 1;
        op.base.get_i("parts", &parts);
        GtLayer& L = layers_[(size_t)l];
        if (parts > 1 && !L.gu_op) L.gu_op = &op;
        else if (parts == 1 && !L.dn_op) L.dn_op = &op;
    }

    int n_bound_layers = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        GtLayer& L = layers_[l];
        if (!L.has_peer) continue;
        L.layer = (int32_t)l;
        auto reject_layer = [&](const char* why) -> bool {
            RAD_WARN("rank %d: gpu tail cannot bind peer layer %zu (%s)", rank_, l, why);
            return false;
        };
        if (!L.gu_op || !L.dn_op) return reject_layer("missing gu/dn moe_gemm_q");

        long long parts = 0, N0 = 0, K0 = 0, N1 = 0, DN0 = 0, DK0 = 0, DK1 = 0;
        long long n_reg = 0, top_k = 0, ag = 128, qg = 128;
        if (!L.gu_op->base.get_i("parts", &parts) || parts != 2)
            return reject_layer("parts != 2");
        if (!L.gu_op->base.get_i("N", &N0) || !L.gu_op->base.get_i("K", &K0))
            return reject_layer("missing gu N/K");
        N1 = N0; L.gu_op->base.get_i("N_odd", &N1);
        if (!L.dn_op->base.get_i("N", &DN0) || !L.dn_op->base.get_i("K", &DK0))
            return reject_layer("missing dn N/K");
        DK1 = DK0; L.dn_op->base.get_i("K_odd", &DK1);
        if (!L.gu_op->base.get_i("n_expert", &n_reg) || !L.gu_op->base.get_i("top_k", &top_k))
            return reject_layer("missing n_expert/top_k");
        L.gu_op->base.get_i("a_group", &ag);
        L.dn_op->base.get_i("a_group", &qg);
        const int64_t wq0 = N0 / parts, wq1 = N1 / parts;
        if (wq0 <= 0 || wq0 != wq1 || K0 <= 0 || K0 != DN0 || DK0 != wq0 ||
            ag <= 0 || (K0 % ag) != 0 ||
            n_reg <= 0 || n_reg > kGpuTailMaxNe || top_k <= 0 ||
            K0 > kGpuTailMaxEmbd || (K0 % 128) != 0 || wq0 > kGpuTailMaxFf || (wq0 % 128) != 0) {
            return reject_layer("unsupported geometry");
        }

        /* Find matching gated_had_quant_i8g between gu and dn. */
        for (size_t oi = (size_t)L.gu_op->index + 1;
             oi < (size_t)L.dn_op->index && oi < P.ops.size(); ++oi) {
            const OpInfo& cand = P.ops[oi];
            if (cand.op != "gated_had_quant_i8g") continue;
            long long qn = 0, grp = 0;
            if (!cand.base.get_i("n", &qn) || qn != wq0) continue;
            if (!cand.base.get_i("group", &grp) || (grp != 128 && grp != 256) || grp != qg) continue;
            const char* act = cand.base.get_s("act");
            const char* dt  = cand.base.get_s("dtype");
            if (!act || (strcmp(act, "silu") != 0 && strcmp(act, "sigmoid") != 0)) continue;
            if (!dt || strcmp(dt, "bf16") != 0) continue;
            L.q_op = &cand;
            L.q_act = act;
            L.q_group = grp;
            break;
        }
        if (!L.q_op) return reject_layer("missing gated_had_quant_i8g");

        std::vector<rad_weight> wgu, wgus, wdn, wdns;
        if (!gt_extract_op_weights(P, *L.gu_op, n_reg, &wgu, &wgus) ||
            !gt_extract_op_weights(P, *L.dn_op, n_reg, &wdn, &wdns)) {
            return reject_layer("weight table extraction failed");
        }

        L.n_reg = n_reg; L.top_k = top_k; L.n_embd = K0;
        L.wq0 = wq0; L.wq1 = wq1; L.wmax = wq0;
        L.a_group = ag;
        L.gu_N0 = N0; L.gu_N1 = N1; L.dn_K0 = DK0; L.dn_K1 = DK1;
        const char* gdt = L.gu_op->base.get_s("dtype");
        const char* ddt = L.dn_op->base.get_s("dtype");
        L.gu_dtype = gdt ? gdt : "";
        L.dn_dtype = ddt ? ddt : "";

        L.parts.resize((size_t)n_reg * 4);
        for (int64_t e = 0; e < n_reg; ++e) {
            L.parts[(size_t)(e * 4 + 0)] = wgu[(size_t)e];
            L.parts[(size_t)(e * 4 + 1)] = wgus[(size_t)e];
            L.parts[(size_t)(e * 4 + 2)] = wdn[(size_t)e];
            L.parts[(size_t)(e * 4 + 3)] = wdns[(size_t)e];
        }

        const rad_weight sample[4] = { wgu[0], wgus[0], wdn[0], wdns[0] };
        L.bytes_per_expert = 0;
        for (int k = 0; k < 4; ++k) {
            const WeightInfo& wi = P.weights[(size_t)sample[k]];
            L.dt4[k] = wi.stored_dtype != RAD_DT_INVALID ? wi.stored_dtype : wi.decl.dtype;
            /* Always use per-rank logical shape (wi.decl.shape), matching Ctx::bind_weights(). */
            L.sh4[k][0] = wi.decl.rank >= 1 ? wi.decl.shape[0] : 1;
            L.sh4[k][1] = wi.decl.rank >= 2 ? wi.decl.shape[1] : 1;
            L.bytes_per_expert += wi.stored_bytes > 0 ? wi.stored_bytes : wi.logical_bytes;
        }

        /* Probe fused moe_gemm_q_gated (only for unclamped silu + group-128 + i8a8h). */
        const Registry::RowFilter gu_filt = gt_layout_filter(P, *L.gu_op);
        double cap_dummy = 0.0;
        const bool can_fuse_gated =
            L.gu_dtype == "i8a8h" && L.q_act == "silu" && L.q_group == 128 &&
            !L.q_op->base.get_f("gate_cap", &cap_dummy) &&
            !L.q_op->base.get_f("up_cap", &cap_dummy);
        if (can_fuse_gated) {
            Geometry g = L.gu_op->base;
            g.set_i("M", 1);
            g.set_i("n_expert", 1);
            g.set_s("a_order", "token");
            if (tail_reg_->select("moe_gemm_q_gated", g, RAD_DOMAIN_DEVICE, nullptr, false, &gu_filt)) {
                L.gu_gated = true;
                L.gu_token = true;
            }
        }
        if (!L.gu_gated) {
            any_ungated_ = true;
            Geometry g = L.gu_op->base;
            g.set_i("M", 1);
            g.set_i("n_expert", 1);
            g.set_s("a_order", "token");
            if (tail_reg_->select("moe_gemm_q", g, RAD_DOMAIN_DEVICE, nullptr, false, &gu_filt))
                L.gu_token = true;
        }

        L.geom_key = fmt("%s|%s|%s|%lld|%lld|%lld|%lld|%d|%d", L.gu_dtype.c_str(),
                         L.dn_dtype.c_str(), L.q_act.c_str(), (long long)L.n_embd,
                         (long long)L.wq0, (long long)L.a_group, (long long)L.q_group,
                         L.gu_gated ? 1 : 0, L.gu_token ? 1 : 0);
        L.eligible = true;
        max_embd_ = std::max(max_embd_, L.n_embd);
        max_wmax_ = std::max(max_wmax_, L.wmax);
        max_nas_  = std::max(max_nas_, L.n_embd / L.a_group);
        ++n_bound_layers;
    }

    if (n_bound_layers == 0 || max_embd_ <= 0 || max_wmax_ <= 0) return false;

    const int saved_dev = dev_current();
    auto fail_open = [&](const char* why) -> bool {
        RAD_WARN("rank %d: gpu tail open failed on card %d (%s): %s", rank_, tail_dev_, why,
                 rad_dev_last_error());
        if (saved_dev >= 0) (void)rad_dev_set(saved_dev);
        close();
        return false;
    };

    /* 1. Allocate rank-GPU control block. */
    if (!cfg_.rank_stream) return fail_open("no rank stream");
    if (rad_dev_set(rank_dev_) < 0) return fail_open("rad_dev_set(rank_dev)");
    ctl_ = static_cast<gt::Ctl*>(rad_dev_alloc(sizeof(gt::Ctl), RAD_MEM_DEVICE));
    if (!ctl_) return fail_open("alloc ctl");
    if (rad_memset_async(ctl_, 0, sizeof(gt::Ctl), cfg_.rank_stream) < 0)
        return fail_open("memset ctl");

    /* 2. Allocate pinned host-mapped mailbox, map tables, output plane, staging prefix, and stats. */
    auto alloc_mapped = [](int64_t bytes, void** host_out, void** dev_out) -> bool {
        void* h = rad_dev_alloc(bytes, RAD_MEM_HOST_MAPPED);
        if (!h) return false;
        std::memset(h, 0, (size_t)bytes);
        void* d = rad_dev_device_ptr(h);
        if (!d) { rad_dev_free(h, RAD_MEM_HOST_MAPPED); return false; }
        *host_out = h;
        *dev_out = d;
        return true;
    };

    void *h = nullptr, *d = nullptr;
    const size_t map_entries = layers_.size() * (size_t)kGpuTailMaxNe * 4;
    if (!alloc_mapped((int64_t)(map_entries * 2 * sizeof(void*)), &h, &d))
        return fail_open("alloc map_pool");
    map_pool_host_ = static_cast<void**>(h);
    map_pool_dev_  = static_cast<void**>(d);
    for (size_t l = 0; l < layers_.size(); ++l) {
        layers_[l].map_host     = map_pool_host_ + l * (size_t)kGpuTailMaxNe * 4;
        layers_[l].map_dev      = map_pool_dev_  + l * (size_t)kGpuTailMaxNe * 4;
        layers_[l].init_map_dev = map_pool_dev_  + map_entries + l * (size_t)kGpuTailMaxNe * 4;
    }
    if (!alloc_mapped((int64_t)sizeof(gt::Mailbox), &h, &d)) return fail_open("alloc Mailbox");
    box_host_ = static_cast<gt::Mailbox*>(h);
    box_dev_  = static_cast<gt::Mailbox*>(d);

    const int64_t aq_bytes = (int64_t)kGpuTailTileRows * max_embd_;
    const int64_t as_bytes = (int64_t)kGpuTailTileRows * max_nas_ * 4;
    void* aq_dev = nullptr; void* as_dev = nullptr;
    if (!alloc_mapped(aq_bytes, &h, &aq_dev)) return fail_open("alloc aq");
    aq_host_ = static_cast<int8_t*>(h);
    box_host_->aq_dev = (uint64_t)(uintptr_t)aq_dev;
    if (!alloc_mapped(as_bytes, &h, &as_dev)) return fail_open("alloc as");
    as_host_ = static_cast<float*>(h);
    box_host_->as_dev = (uint64_t)(uintptr_t)as_dev;

    if (!alloc_mapped((int64_t)sizeof(uint32_t) * 16, &h, &d)) return fail_open("alloc gdone");
    gdone_host_ = static_cast<uint32_t*>(h);
    gdone_dev_  = static_cast<uint32_t*>(d);

    if (!alloc_mapped((int64_t)sizeof(gt::OutMeta), &h, &d)) return fail_open("alloc OutMeta");
    meta_host_ = static_cast<gt::OutMeta*>(h);
    meta_dev_  = static_cast<gt::OutMeta*>(d);

    const int64_t plane_bytes = (int64_t)kGpuTailTileSlots * max_embd_ * 2;
    if (!alloc_mapped(plane_bytes, &h, &d)) return fail_open("alloc plane");
    plane_host_ = static_cast<uint16_t*>(h);
    plane_dev_  = static_cast<uint16_t*>(d);

    if (!alloc_mapped((int64_t)sizeof(gt::HostStats), &h, &d)) return fail_open("alloc HostStats");
    hst_host_ = static_cast<gt::HostStats*>(h);
    hst_dev_  = static_cast<gt::HostStats*>(d);

    if (!alloc_mapped((int64_t)(map_entries * sizeof(void*)), &h, &d))
        return fail_open("alloc init_ptrs");
    init_ptrs_host_ = static_cast<void**>(h);
    init_ptrs_dev_  = static_cast<void**>(d);
    for (size_t i = 0; i < map_entries; ++i)
        map_pool_host_[map_entries + i] = (void*)(init_ptrs_dev_ + i);
    gt_sfence();
    rad_dev_host_wrote();

    /* Worst-case packed staging prefix size (covers both token-order and expanded order). */
    const GtPack worst = gt_pack_layout(kGpuTailTileSlots, max_embd_, max_nas_, kGpuTailMaxNe,
                                        kGpuTailTileSlots, kGpuTailTileRows, kGpuTailTileSlots,
                                        true);
    stage_cap_ = worst.total;
    if (!alloc_mapped(stage_cap_, &h, &d)) return fail_open("alloc stage");
    stage_host_ = static_cast<uint8_t*>(h);
    stage_dev_  = static_cast<uint8_t*>(d);

    /* Optional P2P direct D2H: allocate cached non-pageable plane + gdone on rank card so tail
     * GPU writes reduced outputs directly into rank VRAM (RADIANCE_GPU_TAIL_P2P=0 disables). */
    const char* p2p_env = getenv("RADIANCE_GPU_TAIL_P2P");
    const bool want_p2p = !check_ && (!p2p_env || atoi(p2p_env) != 0);
    if (want_p2p && rad_dev_peer_access(tail_dev_, rank_dev_) == 1 &&
        rad_dev_enable_peer(tail_dev_, rank_dev_) >= 0) {
        if (rad_dev_set(rank_dev_) >= 0) {
            uint16_t* pp = static_cast<uint16_t*>(rad_dev_alloc_peer(plane_bytes));
            uint32_t* pg = static_cast<uint32_t*>(rad_dev_alloc_peer(64));
            if (pp && pg && rad_memset_async(pg, 0, 64, cfg_.rank_stream) >= 0) {
                p2p_plane_ = pp;
                p2p_gdone_ = pg;
            } else {
                if (pp) rad_dev_free(pp, RAD_MEM_DEVICE);
                if (pg) rad_dev_free(pg, RAD_MEM_DEVICE);
            }
        }
    }
    if (rad_stream_sync(cfg_.rank_stream) < 0) return fail_open("sync rank_stream");

    /* Watchdog: 5 seconds in rank-GPU wall-clock ticks (100 MHz nominal on AMD RDNA). */
    watchdog_limit_ = 500000000ull;

    /* 3. Allocate tail-GPU stream and working buffers. */
    if (rad_dev_set(tail_dev_) < 0) return fail_open("rad_dev_set(tail_dev)");
    if (rad_stream_create(&tail_stream_, 1) < 0 || !tail_stream_)
        return fail_open("rad_stream_create(tail_stream)");

    auto alloc_tail = [](int64_t bytes, uint64_t* out) -> bool {
        void* p = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        if (!p) return false;
        *out = (uint64_t)(uintptr_t)p;
        return true;
    };
    if (!alloc_tail(stage_cap_, &d_act_)) return fail_open("alloc d_act");
    if (any_ungated_) {
        if (!alloc_tail((int64_t)kGpuTailTileSlots * 2 * max_wmax_ * 2, &d_egu_))
            return fail_open("alloc d_egu");
    }
    if (!alloc_tail((int64_t)kGpuTailTileSlots * max_wmax_, &d_qq_)) return fail_open("alloc d_qq");
    if (!alloc_tail((int64_t)kGpuTailTileSlots * (max_wmax_ / 128) * 4, &d_qs_))
        return fail_open("alloc d_qs");
    if (!alloc_tail((int64_t)kGpuTailTileSlots * max_embd_ * 2, &d_yout_))
        return fail_open("alloc d_yout");
    d_done_cnt_ = static_cast<uint32_t*>(rad_dev_alloc(64, RAD_MEM_DEVICE));
    if (!d_done_cnt_) return fail_open("alloc d_done_cnt");
    if (rad_memset_async(d_done_cnt_, 0, 64, tail_stream_) < 0) return fail_open("memset d_done_cnt");
    if (rad_stream_sync(tail_stream_) < 0) return fail_open("sync tail_stream");

    /* Host-side L1 scratch vectors for zero-allocation hot-path packing. */
    jobs_l_.resize(kGpuTailMaxNe);
    slot_l_.resize(kGpuTailTileSlots);
    ew_l_.resize(kGpuTailTileSlots);
    tok_seen_.assign(kGpuTailTileRows, 0);
    tok_map_.assign(kGpuTailTileRows, 0);
    tok_cnt_.assign(kGpuTailTileRows, 0);
    tok_cur_.assign(kGpuTailTileRows, 0);

    if (saved_dev >= 0) (void)rad_dev_set(saved_dev);

    closed_ = false;
    stop_.store(0, std::memory_order_release);
    worker_ = std::thread([this] { worker_loop(); });

    RAD_INFO("rank %d: gpu tail armed on card %d (%s): %d layer(s), %lld peer experts (%s), "
             "D2H %s%s", rank_, tail_dev_, tail_arch_.c_str(), n_bound_layers,
             (long long)peer_experts_, humanb(peer_slab_bytes_).c_str(),
             p2p_plane_ ? "P2P direct" : "pinned host",
             check_ ? " [RADIANCE_GPU_TAIL_CHECK=1]" : "");
    return true;
}

bool GpuTail::ensure_scratch(int64_t sb) {
    if (sb <= d_scratch_cap_) return true;
    if (d_scratch_) {
        if (tail_stream_) (void)rad_stream_sync(tail_stream_);
        rad_dev_free((void*)(uintptr_t)d_scratch_, RAD_MEM_DEVICE);
        d_scratch_ = 0;
        d_scratch_cap_ = 0;
    }
    void* p = rad_dev_alloc(sb, RAD_MEM_DEVICE);
    if (!p) return false;
    d_scratch_ = (uint64_t)(uintptr_t)p;
    d_scratch_cap_ = sb;
    return true;
}

void GpuTail::signal_gdone_host(uint32_t seq) {
    if (!gdone_host_) return;
    __atomic_store_n(gdone_host_, seq, __ATOMIC_RELEASE);
    if (p2p_gdone_ && tail_stream_) {
        gt_sfence();
        rad_dev_host_wrote();
        (void)rad_memcpy_async(p2p_gdone_, gdone_dev_, sizeof(uint32_t), tail_stream_);
    }
}

int GpuTail::launch_inst(const GtKernelInst& k, RadTensor* t, int n_t) {
    if (!k.r.row || !k.r.row->info || !k.r.row->info->launch) return RAD_E_STATE;
    RadArgs a{};
    a.t = t;
    a.n_t = n_t;
    a.p = k.r.geom.params();
    a.n_p = k.r.geom.n_params();
    a.scratch = k.scratch_bytes > 0 ? (void*)(uintptr_t)d_scratch_ : nullptr;
    a.scratch_bytes = k.scratch_bytes;
    a.instance = k.r.instance;
    a.rank = rank_;
    a.world_size = world_;
    a.kv_used_max_h = -1;
    a.wgp_count = tail_wgp_;
    return k.r.row->info->launch(&a, tail_stream_);
}

GtBucketKernels* GpuTail::get_bucket(const GtLayer& L, int64_t ne_eff) {
    const std::string key = L.geom_key + "|ne=" + std::to_string(ne_eff);
    auto it = bucket_cache_.find(key);
    if (it != bucket_cache_.end()) return it->second.ready ? &it->second : nullptr;

    GtBucketKernels& bk = bucket_cache_[key];
    const Program& P = *cfg_.program;
    const Registry::RowFilter gu_filt = gt_layout_filter(P, *L.gu_op);
    const Registry::RowFilter dn_filt = gt_layout_filter(P, *L.dn_op);

    Geometry gu_g = L.gu_op->base;
    gu_g.set_i("n_expert", ne_eff);
    gu_g.set_s("a_order", L.gu_token ? "token" : "sorted");
    const char* gu_op_name = L.gu_gated ? "moe_gemm_q_gated" : "moe_gemm_q";
    bk.gu_bands = tail_reg_->build_bands(gu_op_name, "M", 1, kGpuTailTileSlots, gu_g, &gu_filt);

    Geometry dn_g = L.dn_op->base;
    dn_g.set_i("n_expert", ne_eff);
    bk.dn_bands = tail_reg_->build_bands("moe_gemm_q", "M", 1, kGpuTailTileSlots, dn_g, &dn_filt);

    auto init_bands = [&](std::vector<Band>& bands, std::vector<GtKernelInst>& insts) -> bool {
        if (bands.empty()) return false;
        insts.resize(bands.size());
        for (size_t i = 0; i < bands.size(); ++i) {
            Resolved& res = bands[i].dom[RAD_DOMAIN_DEVICE];
            if (!res.row) return false;
            if (tail_reg_->init_instance(res, rank_, world_) < 0) return false;
            const int64_t sb = tail_reg_->scratch_size(res, rank_, world_);
            if (sb < 0 || !ensure_scratch(sb)) return false;
            insts[i].r = res;
            insts[i].scratch_bytes = sb;
        }
        return true;
    };

    if (!init_bands(bk.gu_bands, bk.gu_inst) || !init_bands(bk.dn_bands, bk.dn_inst))
        return nullptr;
    bk.ready = true;
    return &bk;
}

GtKernelInst* GpuTail::get_quant(const GtLayer& L, int64_t T) {
    const std::string key = fmt("%s|%lld|%lld", L.q_act.c_str(), (long long)L.wmax,
                                (long long)L.q_group);
    auto& bands = q_bands_[key];
    auto& insts = q_inst_[key];
    if (bands.empty()) {
        Geometry qg = L.q_op->base;
        bands = tail_reg_->build_bands("gated_had_quant_i8g", "M", 1, kGpuTailTileSlots, qg);
        insts.resize(bands.size());
        for (size_t i = 0; i < bands.size(); ++i) {
            Resolved& res = bands[i].dom[RAD_DOMAIN_DEVICE];
            if (!res.row || tail_reg_->init_instance(res, rank_, world_) < 0) {
                bands.clear(); insts.clear(); return nullptr;
            }
            const int64_t sb = tail_reg_->scratch_size(res, rank_, world_);
            if (sb < 0 || !ensure_scratch(sb)) {
                bands.clear(); insts.clear(); return nullptr;
            }
            insts[i].r = res;
            insts[i].scratch_bytes = sb;
        }
    }
    for (size_t i = 0; i < bands.size(); ++i)
        if (T <= bands[i].hi) return &insts[i];
    return insts.empty() ? nullptr : &insts.back();
}

int GpuTail::post(Ctx& ctx, const RadCpuTail& d) {
    if (closed_ || d.layer < 0 || (size_t)d.layer >= layers_.size()) return 0;
    GtLayer& L = layers_[(size_t)d.layer];
    if (!L.eligible || !L.has_peer) return 0;
    if (d.rows <= 0 || d.rows > kGpuTailTileRows || d.rows * d.top_k > kGpuTailTileSlots ||
        d.n_reg != L.n_reg || d.n_embd != L.n_embd || d.a_group != L.a_group)
        return 0;

    RadStream s = ctx.tail_cur_stream();

    /* Bind to live Ctx weight tables once they exist (Pass 2+). Written directly to host-mapped
     * L.map_host (no async copies from pageable memory during PassTape recording). On Pass 1,
     * mirror live pointers from Mover::residency() into init_ptrs so rank GEMMs never dereference
     * a PeerVRAM pointer, and mark unready so PassTape records Pass 2+ with kTapeCtTable. */
    if (!L.bound_wtab) {
        std::vector<void*> entries((size_t)L.n_reg * 4, nullptr);
        std::vector<int32_t> slots;
        bool all = true;
        for (size_t i = 0; i < L.parts.size(); ++i) {
            int32_t slot = -1;
            void** dev_ent = nullptr;
            if (!ctx.tail_lookup_wtab(L.parts[i], &slot, &dev_ent)) {
                all = false;
                break;
            }
            entries[i] = (void*)dev_ent;
            if (slot >= 0 && std::find(slots.begin(), slots.end(), slot) == slots.end())
                slots.push_back(slot);
        }
        if (all) {
            for (size_t i = 0; i < entries.size(); ++i) L.map_host[i] = entries[i];
            gt_sfence();
            rad_dev_host_wrote();
            L.wtab_slots = std::move(slots);
            L.bound_wtab = true;
        } else {
            ctx.tail_mark_unready();
            const ResidencyTable* rt = ctx.tail_residency();
            const size_t base = (size_t)d.layer * (size_t)kGpuTailMaxNe * 4;
            for (size_t i = 0; i < L.parts.size(); ++i) {
                const WeightSlot* ws = rt ? rt->lookup(L.parts[i]) : nullptr;
                init_ptrs_host_[base + i] = ws ? ws->ptr : nullptr;
            }
            gt_sfence();
            rad_dev_host_wrote();
        }
    }

    if (L.bound_wtab) {
        for (int32_t slot : L.wtab_slots) RAD_TRY(ctx.tail_refresh_slot(slot));
    }

    int32_t* eoff   = static_cast<int32_t*>(ctx.tail_buf_ptr(d.eoff));
    int32_t* sorted = static_cast<int32_t*>(ctx.tail_buf_ptr(d.sorted));
    const char* aq  = static_cast<const char*>(ctx.tail_buf_ptr(d.aq));
    const char* as  = static_cast<const char*>(ctx.tail_buf_ptr(d.as));
    if (!eoff || !sorted || !aq || !as) return 0;

    const int gmode = (d.gather_tail && d.ew) ? 1 : 0;
    const void* ew_ptr = nullptr;
    if (gmode) {
        const char* ew_base = static_cast<const char*>(ctx.tail_buf_ptr(d.ew));
        if (ew_base) ew_ptr = ew_base + d.r0 * d.top_k * (d.ew_f32 ? 4 : 2);
    }
    const int64_t n_as = d.n_embd / d.a_group;
    void* const* layer_map = L.bound_wtab ? L.map_dev : L.init_map_dev;
    if (rad_gt_post_launch(eoff, sorted, (int)(d.rows * d.top_k), (int)d.n_reg, layer_map, pools_,
                           (const int8_t*)(aq + d.r0 * d.n_embd),
                           (const float*)(as + d.r0 * n_as * 4), ew_ptr, d.ew_f32, (int)d.rows,
                           (int)d.n_embd, (int)n_as, (int)d.top_k, d.layer, (int)L.wq0,
                           (int)L.wq1, (int)L.wmax, gmode, box_dev_, gdone_dev_, ctl_, hst_dev_,
                           (void*)s) < 0)
        return RAD_E_DEVICE;
    return gmode ? 2 : 1;
}

int GpuTail::merge(Ctx& ctx, rad_buf edn, int64_t n_embd) {
    if (closed_) return RAD_OK;
    uint16_t* dst = static_cast<uint16_t*>(ctx.tail_buf_ptr(edn));
    if (!dst) return RAD_E_INVAL;
    const uint32_t* gd = p2p_gdone_ ? p2p_gdone_ : gdone_dev_;
    const uint16_t* pl = p2p_plane_ ? p2p_plane_ : plane_dev_;
    if (rad_gt_merge_launch(ctl_, gd, pl, dst, (int)n_embd, hst_dev_, watchdog_limit_,
                            (void*)ctx.tail_cur_stream()) < 0)
        return RAD_E_DEVICE;
    return RAD_OK;
}

int GpuTail::merge_add(Ctx& ctx, rad_buf y, int64_t n_embd, int64_t r0, int64_t rows) {
    (void)rows;
    if (closed_) return RAD_OK;
    uint16_t* base = static_cast<uint16_t*>(ctx.tail_buf_ptr(y));
    if (!base) return RAD_E_INVAL;
    uint16_t* dst = base + r0 * n_embd;
    const uint32_t* gd = p2p_gdone_ ? p2p_gdone_ : gdone_dev_;
    const uint16_t* pl = p2p_plane_ ? p2p_plane_ : plane_dev_;
    if (rad_gt_merge_add_launch(ctl_, gd, meta_dev_, pl, dst, (int)n_embd, hst_dev_,
                                watchdog_limit_, (void*)ctx.tail_cur_stream()) < 0)
        return RAD_E_DEVICE;
    return RAD_OK;
}

void GpuTail::kick() {
    eng_idle_.store(0, std::memory_order_release);
    kick_.fetch_add(1, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire)) gt_futex_wake(&kick_);
}

void GpuTail::idle() {
    if (!eng_idle_.load(std::memory_order_acquire)) {
        idle_since_ns_.store(rad_mono_ns(), std::memory_order_release);
        eng_idle_.store(1, std::memory_order_release);
    }
}

int GpuTail::quiesce() {
    if (closed_ || !tail_stream_) return RAD_OK;
    std::lock_guard<std::mutex> lk(pass_mu_);
    const int saved = dev_current();
    int rc = RAD_OK;
    if (tail_dev_ >= 0 && (rc = rad_dev_set(tail_dev_)) >= 0)
        rc = rad_stream_sync(tail_stream_);
    if (saved >= 0) (void)rad_dev_set(saved);
    return rc;
}

void GpuTail::poll(Ctx& ctx) {
    if (closed_ || dead_reported_ || !hst_host_) return;
    if (__atomic_load_n(&hst_host_->dead, __ATOMIC_ACQUIRE) != 0u) {
        dead_reported_ = true;
        const uint32_t layer = __atomic_load_n(&hst_host_->err_layer, __ATOMIC_RELAXED);
        const uint64_t to = __atomic_load_n(&hst_host_->timeouts, __ATOMIC_RELAXED);
        std::string msg = fmt("rank %d: gpu tail on card %d timed out or failed at layer %u "
                              "(%llu timeouts); stopping to avoid reading unbacked peer experts",
                              rank_, tail_dev_, layer, (unsigned long long)to);
        RAD_ERR("%s", msg.c_str());
        ctx.tail_fail_step(RAD_E_DEVICE, std::move(msg));
    }
}

TailMetrics GpuTail::snapshot() const {
    TailMetrics m;
    if (closed_) return m;
    m.on          = true;
    m.dev         = tail_dev_;
    m.arch        = tail_arch_;
    m.experts     = peer_experts_;
    m.slab_bytes  = peer_slab_bytes_;
    m.passes      = live_.passes.load(std::memory_order_relaxed);
    m.expert_runs = live_.expert_runs.load(std::memory_order_relaxed);
    m.rows        = live_.rows.load(std::memory_order_relaxed);
    m.pads        = live_.pads.load(std::memory_order_relaxed);
    m.empty       = live_.empty.load(std::memory_order_relaxed);
    m.failed      = live_.failed.load(std::memory_order_relaxed);
    m.bytes_read  = live_.bytes_read.load(std::memory_order_relaxed);
    m.act_bytes   = live_.act_bytes.load(std::memory_order_relaxed);
    m.busy_ns     = live_.busy_ns.load(std::memory_order_relaxed);
    m.wait_ns     = live_.wait_ns.load(std::memory_order_relaxed);
    return m;
}

int GpuTail::run_pass() {
    const gt::Mailbox& b = *box_host_;
    const uint32_t seq = b.seq;
    const int32_t layer = b.layer;
    const int32_t nl = b.n_jobs;
    const int32_t ng = b.n_rows;
    const int32_t rows = b.rows;
    const int32_t n_embd = b.n_embd;
    const int32_t nas = b.n_as;
    const int32_t top_k = b.top_k;
    const int32_t gmode = b.gather_mode;

    if (layer < 0 || (size_t)layer >= layers_.size() || !layers_[(size_t)layer].eligible ||
        nl <= 0 || nl > kGpuTailMaxNe || ng <= 0 || ng > kGpuTailTileSlots ||
        rows <= 0 || rows > kGpuTailTileRows) {
        live_.empty.fetch_add(1, std::memory_order_relaxed);
        signal_gdone_host(seq);
        return RAD_OK;
    }

    const GtLayer& L = layers_[(size_t)layer];

    /* Bulk-copy mailbox payload into L1-resident vectors once to avoid scattered PCIe reads. */
    std::memcpy(jobs_l_.data(), b.jobs, (size_t)nl * sizeof(gt::Job));
    std::memcpy(slot_l_.data(), b.slot, (size_t)ng * sizeof(int32_t));
    if (gmode > 0) std::memcpy(ew_l_.data(), b.ew, (size_t)ng * sizeof(float));

    const int64_t ne_eff = gt_ne_bucket(nl, L.n_reg);
    const int64_t ccnt0 = (ne_eff + 1) / 2;
    const int64_t ccnt1 = ne_eff / 2;
    const int64_t T = ng;
    const int64_t nqs = L.wmax / L.q_group;

    GtBucketKernels* bk = get_bucket(L, ne_eff);
    if (!bk) return RAD_E_UNSUPPORTED;

    /* Determine unique touched tokens (for compact token H2D and on-tail partial gather). */
    uint32_t gen = ++tok_gen_;
    if (gen == 0) {
        std::fill(tok_seen_.begin(), tok_seen_.end(), 0u);
        gen = ++tok_gen_;
    }
    int64_t n_tok_g = 0;
    const bool need_tok_scan = gmode > 0 || (L.gu_token && rows > 16);
    if (need_tok_scan) {
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t t = slot_l_[(size_t)i] / top_k;
            if (t < 0 || t >= rows) return RAD_E_STATE;
            if (tok_seen_[(size_t)t] != gen) {
                tok_seen_[(size_t)t] = gen;
                tok_map_[(size_t)t] = (int32_t)n_tok_g;
                tok_cnt_[(size_t)t] = 1;
                if (gmode > 0) meta_host_->tok[n_tok_g] = t;
                ++n_tok_g;
            } else {
                ++tok_cnt_[(size_t)t];
            }
        }
        if (gmode > 0) meta_host_->n_tok = (uint32_t)n_tok_g;
    }

    const bool compact_tok = L.gu_token && need_tok_scan && n_tok_g < rows;
    const int64_t n_act_rows = L.gu_token ? (compact_tok ? n_tok_g : rows) : T;
    const GtPack pk = gt_pack_layout(n_act_rows, n_embd, nas, ne_eff, T, n_tok_g, ng, gmode > 0);
    if (pk.total > stage_cap_) return RAD_E_SHAPE;

    int8_t*  const sq  = (int8_t*)(stage_host_ + pk.codes);
    float*   const ss  = (float*)(stage_host_ + pk.scales);
    int32_t* const sof = (int32_t*)(stage_host_ + pk.offs);
    int32_t* const sst = (int32_t*)(stage_host_ + pk.sorted);

    /* Build compact offsets and live peer weight pointer tables. */
    int32_t off_acc = 0;
    for (int64_t k = 0; k < nl; ++k) {
        sof[k] = off_acc;
        off_acc += jobs_l_[(size_t)k].n;
    }
    for (int64_t k = nl; k <= ne_eff; ++k) sof[k] = off_acc;

    void** tp[4];
    for (int p = 0; p < 4; ++p) tp[p] = (void**)(stage_host_ + pk.tab[p]);
    const gt::Job& hole = jobs_l_[0];
    for (int64_t k = 0; k < ne_eff; ++k) {
        const gt::Job& jb = k < nl ? jobs_l_[(size_t)k] : hole;
        const int64_t idx = (k & 1) ? (ccnt0 + k / 2) : (k / 2);
        tp[0][idx] = (void*)(uintptr_t)jb.w_gu;
        tp[1][idx] = (void*)(uintptr_t)jb.w_gus;
        tp[2][idx] = (void*)(uintptr_t)jb.w_dn;
        tp[3][idx] = (void*)(uintptr_t)jb.w_dns;
    }

    if (gmode > 0) {
        int32_t*  const toff  = (int32_t*)(stage_host_ + pk.tok_off);
        uint16_t* const tridx = (uint16_t*)(stage_host_ + pk.tok_ridx);
        float*    const tw    = (float*)(stage_host_ + pk.tok_w);
        int32_t acc = 0;
        for (int64_t u = 0; u < n_tok_g; ++u) {
            const int32_t t = meta_host_->tok[u];
            toff[u] = acc;
            tok_cur_[(size_t)u] = acc;
            acc += tok_cnt_[(size_t)t];
        }
        toff[n_tok_g] = acc;
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t sl = slot_l_[(size_t)i];
            const int32_t u = tok_map_[(size_t)(sl / top_k)];
            const int32_t pos = tok_cur_[(size_t)u]++;
            tridx[pos] = (uint16_t)i;
            tw[pos] = ew_l_[(size_t)i];
            if (L.gu_token)
                sst[i] = compact_tok ? (u * top_k + (sl % top_k)) : sl;
        }
    }

    if (L.gu_token && !compact_tok) {
        if (gmode == 0) std::memcpy(sst, slot_l_.data(), (size_t)ng * sizeof(int32_t));
        std::memcpy(sq, aq_host_, (size_t)n_act_rows * (size_t)n_embd);
        std::memcpy(ss, as_host_, (size_t)n_act_rows * (size_t)nas * sizeof(float));
    } else if (L.gu_token && compact_tok) {
        for (int32_t t = 0; t < rows; ++t) {
            if (tok_seen_[(size_t)t] != gen) continue;
            const int32_t u = tok_map_[(size_t)t];
            std::memcpy(sq + (size_t)u * (size_t)n_embd, aq_host_ + (size_t)t * (size_t)n_embd,
                        (size_t)n_embd);
            std::memcpy(ss + (size_t)u * (size_t)nas, as_host_ + (size_t)t * (size_t)nas,
                        (size_t)nas * sizeof(float));
        }
        if (gmode == 0) {
            for (int64_t i = 0; i < ng; ++i) {
                const int32_t sl = slot_l_[(size_t)i];
                sst[i] = tok_map_[(size_t)(sl / top_k)] * top_k + (sl % top_k);
            }
        }
    } else {
        for (int64_t i = 0; i < ng; ++i) {
            const int32_t sl = slot_l_[(size_t)i];
            const int32_t t = sl / top_k;
            std::memcpy(sq + (size_t)i * (size_t)n_embd, aq_host_ + (size_t)t * (size_t)n_embd,
                        (size_t)n_embd);
            std::memcpy(ss + (size_t)i * (size_t)nas, as_host_ + (size_t)t * (size_t)nas,
                        (size_t)nas * sizeof(float));
            sst[i] = sl;
        }
    }

    /* Small-decode direct read from pinned host-mapped memory skips one H2D copy launch. */
    const bool use_direct_dec = rows <= 16 && ne_eff >= 10 && !compact_tok && gmode > 0 &&
                                L.gu_token && !check_;
    const uint64_t dev_base = use_direct_dec ? (uint64_t)(uintptr_t)stage_dev_ : d_act_;
    if (use_direct_dec) {
        gt_sfence();
        rad_dev_host_wrote();
    } else {
        if (gmode > 0) gt_sfence();
        if (rad_memcpy_async((void*)(uintptr_t)d_act_, stage_host_, pk.total, tail_stream_) < 0)
            return RAD_E_DEVICE;
    }

    auto pick_inst = [](const std::vector<Band>& bands, const std::vector<GtKernelInst>& insts,
                        int64_t m) -> const GtKernelInst* {
        for (size_t i = 0; i < bands.size(); ++i)
            if (m <= bands[i].hi) return &insts[i];
        return insts.empty() ? nullptr : &insts.back();
    };
    const GtKernelInst* gu_k = pick_inst(bk->gu_bands, bk->gu_inst, T);
    const GtKernelInst* dn_k = pick_inst(bk->dn_bands, bk->dn_inst, T);
    if (!gu_k || !dn_k) return RAD_E_STATE;

    /* Cork AQL doorbell across gate_up + down + gather_pub so all kernels ring once after H2D. */
    struct BatchGuard {
        RadStream s;
        bool on;
        BatchGuard(RadStream st, bool active) : s(st), on(active) {
            if (on) rad_dev_stream_batch(s, 1);
        }
        void flush() {
            if (on) { rad_dev_stream_batch(s, 0); on = false; }
        }
        ~BatchGuard() { flush(); }
    } batch(tail_stream_, !check_);

    void* const actq    = (void*)(uintptr_t)(dev_base + (uint64_t)pk.codes);
    void* const acts    = (void*)(uintptr_t)(dev_base + (uint64_t)pk.scales);
    void* const off_dev = (void*)(uintptr_t)(dev_base + (uint64_t)pk.offs);
    void* const st_dev  = (void*)(uintptr_t)(dev_base + (uint64_t)pk.sorted);
    const uint64_t gu_tab  = dev_base + (uint64_t)pk.tab[0];
    const uint64_t gus_tab = dev_base + (uint64_t)pk.tab[1];
    const uint64_t dn_tab  = dev_base + (uint64_t)pk.tab[2];
    const uint64_t dns_tab = dev_base + (uint64_t)pk.tab[3];

    /* 1. Gate-up projection (fused moe_gemm_q_gated or moe_gemm_q + gated_had_quant_i8g). */
    {
        const int64_t a_rows = L.gu_token ? n_act_rows : T;
        RadTensor t[10];
        t[0] = gt_t2(actq, RAD_I8, a_rows, n_embd);
        t[1] = gt_t2(acts, RAD_F32, a_rows, nas);
        t[2] = gt_wtab((void*)(uintptr_t)gu_tab,  L.dt4[0], ccnt0, L.sh4[0][0], L.sh4[0][1]);
        t[3] = gt_wtab((void*)(uintptr_t)gus_tab, L.dt4[1], ccnt0, L.sh4[1][0], L.sh4[1][1]);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, ne_eff + 1);
        t[6] = gt_wtab((void*)(uintptr_t)(gu_tab  + (uint64_t)ccnt0 * 8), L.dt4[0], ccnt1,
                       L.sh4[0][0], L.sh4[0][1]);
        t[7] = gt_wtab((void*)(uintptr_t)(gus_tab + (uint64_t)ccnt0 * 8), L.dt4[1], ccnt1,
                       L.sh4[1][0], L.sh4[1][1]);
        if (L.gu_gated) {
            t[8] = gt_t2((void*)(uintptr_t)d_qq_, RAD_I8, T, L.wmax);
            t[9] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
            RAD_TRY(launch_inst(*gu_k, t, 10));
        } else {
            t[8] = gt_t2((void*)(uintptr_t)d_egu_, RAD_BF16, T, L.gu_N0);
            RAD_TRY(launch_inst(*gu_k, t, 9));
            GtKernelInst* qk = get_quant(L, T);
            if (!qk) return RAD_E_UNSUPPORTED;
            RadTensor qt[4];
            qt[0] = gt_t2((void*)(uintptr_t)d_egu_, RAD_BF16, T, 2 * L.wmax);
            qt[1] = gt_t2((void*)(uintptr_t)d_qq_, RAD_I8, T, L.wmax);
            qt[2] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
            qt[3] = RadTensor{};
            RAD_TRY(launch_inst(*qk, qt, 4));
        }
    }

    /* 2. Down projection into tail VRAM `d_yout_`. */
    {
        RadTensor t[9];
        t[0] = gt_t2((void*)(uintptr_t)d_qq_, RAD_I8, T, L.wmax);
        t[1] = gt_t2((void*)(uintptr_t)d_qs_, RAD_F32, T, nqs);
        t[2] = gt_wtab((void*)(uintptr_t)dn_tab,  L.dt4[2], ccnt0, L.sh4[2][0], L.sh4[2][1]);
        t[3] = gt_wtab((void*)(uintptr_t)dns_tab, L.dt4[3], ccnt0, L.sh4[3][0], L.sh4[3][1]);
        t[4] = gt_t1(st_dev, RAD_I32, T);
        t[5] = gt_t1(off_dev, RAD_I32, ne_eff + 1);
        t[6] = gt_wtab((void*)(uintptr_t)(dn_tab  + (uint64_t)ccnt0 * 8), L.dt4[2], ccnt1,
                       L.sh4[2][0], L.sh4[2][1]);
        t[7] = gt_wtab((void*)(uintptr_t)(dns_tab + (uint64_t)ccnt0 * 8), L.dt4[3], ccnt1,
                       L.sh4[3][0], L.sh4[3][1]);
        t[8] = gt_t2((void*)(uintptr_t)d_yout_, RAD_BF16, T, n_embd);
        RAD_TRY(launch_inst(*dn_k, t, 9));
    }

    /* 3. Publish results to rank card: on-tail bf16 partial gather or bulk link copy + gdone. */
    uint32_t* pub_gdone = check_ ? nullptr : gdone_dev_;
    uint32_t* pub_peer  = check_ ? nullptr : p2p_gdone_;
    uint16_t* dst_plane = p2p_plane_ ? p2p_plane_ : plane_dev_;
    if (gmode > 0) {
        const int32_t*  tok_off_dev  = (const int32_t*)(uintptr_t)(dev_base + (uint64_t)pk.tok_off);
        const uint16_t* tok_ridx_dev = (const uint16_t*)(uintptr_t)(dev_base + (uint64_t)pk.tok_ridx);
        const float*    tok_w_dev    = (const float*)(uintptr_t)(dev_base + (uint64_t)pk.tok_w);
        if (rad_gt_gather_pub(dst_plane, (const uint16_t*)(uintptr_t)d_yout_, tok_off_dev,
                              tok_ridx_dev, tok_w_dev, (int)n_tok_g, n_embd, d_done_cnt_,
                              pub_gdone, pub_peer, seq, (void*)tail_stream_) < 0)
            return RAD_E_DEVICE;
    } else {
        const uint64_t bytes = (uint64_t)ng * (uint64_t)n_embd * 2ull;
        if (rad_gt_copy_pub(dst_plane, (const void*)(uintptr_t)d_yout_, bytes, pub_gdone, pub_peer,
                            seq, (void*)tail_stream_) < 0)
            return RAD_E_DEVICE;
    }
    batch.flush();

    /* Optional self-check (RADIANCE_GPU_TAIL_CHECK=1): verify finite outputs and compare on-tail
     * gather against host fp32 reference before releasing gdone. */
    if (check_) {
        RAD_TRY(rad_stream_sync(tail_stream_));
        const int64_t out_rows = gmode > 0 ? n_tok_g : ng;
        bool bad = false;
        for (int64_t i = 0; i < out_rows * n_embd; ++i) {
            const float v = gt_bf16_to_f32(plane_host_[i]);
            if (!std::isfinite(v)) { bad = true; break; }
        }
        if (gmode > 0 && !bad) {
            std::vector<uint16_t> y_h((size_t)ng * (size_t)n_embd);
            RAD_TRY(rad_memcpy_async(y_h.data(), (const void*)(uintptr_t)d_yout_,
                                     (int64_t)(y_h.size() * 2), tail_stream_));
            RAD_TRY(rad_stream_sync(tail_stream_));
            const int32_t*  toff  = (const int32_t*)(stage_host_ + pk.tok_off);
            const uint16_t* tridx = (const uint16_t*)(stage_host_ + pk.tok_ridx);
            const float*    tw    = (const float*)(stage_host_ + pk.tok_w);
            double mx = 0.0;
            for (int64_t u = 0; u < n_tok_g; ++u) {
                for (int64_t c = 0; c < n_embd; ++c) {
                    float acc = 0.0f;
                    for (int32_t p = toff[u]; p < toff[u + 1]; ++p)
                        acc += tw[p] * gt_bf16_to_f32(y_h[(size_t)tridx[p] * (size_t)n_embd + (size_t)c]);
                    const float ref = gt_bf16_to_f32(gt_f32_to_bf16(acc));
                    const float got = gt_bf16_to_f32(plane_host_[(size_t)u * (size_t)n_embd + (size_t)c]);
                    mx = std::max(mx, (double)std::fabs(got - ref));
                }
            }
            check_max_abs_ = std::max(check_max_abs_, mx);
        }
        ++check_passes_;
        if (bad)
            RAD_WARN("rank %d: gpu tail CHECK: non-finite value at layer %d (pass %llu)", rank_,
                     layer, (unsigned long long)check_passes_);
        gt_sfence();
        __atomic_store_n(gdone_host_, seq, __ATOMIC_RELEASE);
    }

    const uint64_t out_bytes = (uint64_t)(gmode > 0 ? n_tok_g : ng) * (uint64_t)n_embd * 2ull;
    const uint64_t in_bytes  = (uint64_t)n_act_rows * ((uint64_t)n_embd + (uint64_t)nas * 4ull);
    live_.passes.fetch_add(1, std::memory_order_relaxed);
    live_.expert_runs.fetch_add((uint64_t)nl, std::memory_order_relaxed);
    live_.rows.fetch_add((uint64_t)ng, std::memory_order_relaxed);
    live_.bytes_read.fetch_add((uint64_t)nl * (uint64_t)L.bytes_per_expert,
                               std::memory_order_relaxed);
    live_.act_bytes.fetch_add(in_bytes + out_bytes, std::memory_order_relaxed);
    return RAD_OK;
}

void GpuTail::worker_loop() {
    EngineScope es(cfg_.owner, cfg_.model_name.c_str());
    (void)rad_dev_set(tail_dev_);
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-gt%d", rank_);
    pthread_setname_np(pthread_self(), nm);

    uint32_t last = 0;
    uint64_t done_ns = 0;
    constexpr uint64_t kIdleSleepNs = 2000000ull; /* 2 ms idle before futex sleep */

    while (!stop_.load(std::memory_order_acquire)) {
        const uint32_t seq = __atomic_load_n(&box_host_->seq, __ATOMIC_ACQUIRE);
        if (seq == last) {
            for (int i = 0; i < 4000; ++i) {
                if (__atomic_load_n(&box_host_->seq, __ATOMIC_ACQUIRE) != last) break;
                gt_pause();
            }
            if (__atomic_load_n(&box_host_->seq, __ATOMIC_ACQUIRE) == last) {
                if (eng_idle_.load(std::memory_order_acquire)) {
                    const uint64_t since = idle_since_ns_.load(std::memory_order_acquire);
                    const uint64_t now = rad_mono_ns();
                    if (now >= since && now - since >= kIdleSleepNs) {
                        done_ns = 0;
                        sleeping_.store(1, std::memory_order_release);
                        const uint32_t k = kick_.load(std::memory_order_acquire);
                        if (eng_idle_.load(std::memory_order_acquire) &&
                            __atomic_load_n(&box_host_->seq, __ATOMIC_ACQUIRE) == last &&
                            !stop_.load(std::memory_order_acquire))
                            gt_futex_wait(&kick_, k, 200);
                        sleeping_.store(0, std::memory_order_release);
                        continue;
                    }
                }
#if defined(__x86_64__)
                if (gt_have_mwaitx()) gt_mwaitx_nap(&box_host_->seq);
                else if (gt_have_waitpkg()) gt_umwait_nap(&box_host_->seq);
                else gt_pause();
#else
                gt_pause();
#endif
            }
            continue;
        }
        last = seq;
        const uint64_t t0 = rad_mono_ns();
        if (done_ns && t0 > done_ns && (t0 - done_ns) < 100000000ull)
            live_.wait_ns.fetch_add(t0 - done_ns, std::memory_order_relaxed);
        done_ns = 0;

        int rc = RAD_OK;
        {
            std::lock_guard<std::mutex> lk(pass_mu_);
            rc = run_pass();
            if (rc < 0) {
                live_.failed.fetch_add(1, std::memory_order_relaxed);
                RAD_ERR("rank %d: gpu tail dispatch failed at layer %d: %s", rank_, box_host_->layer,
                        rad_strerror(rc));
                __atomic_store_n(&hst_host_->err_layer, (uint32_t)std::max(0, box_host_->layer),
                                 __ATOMIC_RELAXED);
                __atomic_store_n(&hst_host_->dead, 1u, __ATOMIC_RELEASE);
                signal_gdone_host(seq);
            }
        }
        const uint64_t t1 = rad_mono_ns();
        if (t1 > t0) live_.busy_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
        done_ns = t1;
    }
}

void GpuTail::close() {
    if (closed_ && !worker_.joinable() && !tail_stream_ && !ctl_ && !box_host_) return;
    closed_ = true;
    stop_.store(1, std::memory_order_release);
    kick_.fetch_add(1, std::memory_order_release);
    gt_futex_wake(&kick_);
    if (worker_.joinable()) worker_.join();

    if (check_ && check_passes_ > 0)
        RAD_INFO("rank %d: gpu tail CHECK summary: %llu passes, max_abs %.3e", rank_,
                 (unsigned long long)check_passes_, check_max_abs_);

    const int saved_dev = dev_current();
    if (tail_dev_ >= 0 && rad_dev_set(tail_dev_) >= 0) {
        if (tail_stream_) {
            (void)rad_stream_sync(tail_stream_);
            (void)rad_stream_destroy(tail_stream_);
            tail_stream_ = nullptr;
        }
        bucket_cache_.clear();
        q_bands_.clear();
        q_inst_.clear();
        if (tail_reg_) { tail_reg_->close(); tail_reg_.reset(); }
        auto free_dev = [](uint64_t& p) {
            if (p) { rad_dev_free((void*)(uintptr_t)p, RAD_MEM_DEVICE); p = 0; }
        };
        free_dev(d_act_);
        free_dev(d_egu_);
        free_dev(d_qq_);
        free_dev(d_qs_);
        free_dev(d_yout_);
        free_dev(d_scratch_);
        d_scratch_cap_ = 0;
        if (d_done_cnt_) { rad_dev_free(d_done_cnt_, RAD_MEM_DEVICE); d_done_cnt_ = nullptr; }
    }
    if (rank_dev_ >= 0 && rad_dev_set(rank_dev_) >= 0) {
        if (ctl_) { rad_dev_free(ctl_, RAD_MEM_DEVICE); ctl_ = nullptr; }
        if (p2p_plane_) { rad_dev_free(p2p_plane_, RAD_MEM_DEVICE); p2p_plane_ = nullptr; }
        if (p2p_gdone_) { rad_dev_free(p2p_gdone_, RAD_MEM_DEVICE); p2p_gdone_ = nullptr; }
    }
    auto free_mapped = [](auto*& p) {
        if (p) { rad_dev_free((void*)p, RAD_MEM_HOST_MAPPED); p = nullptr; }
    };
    free_mapped(map_pool_host_); map_pool_dev_ = nullptr;
    free_mapped(box_host_); box_dev_ = nullptr;
    free_mapped(aq_host_);
    free_mapped(as_host_);
    free_mapped(gdone_host_); gdone_dev_ = nullptr;
    free_mapped(meta_host_); meta_dev_ = nullptr;
    free_mapped(plane_host_); plane_dev_ = nullptr;
    free_mapped(stage_host_); stage_dev_ = nullptr;
    free_mapped(hst_host_); hst_dev_ = nullptr;
    free_mapped(init_ptrs_host_); init_ptrs_dev_ = nullptr;

    if (saved_dev >= 0) (void)rad_dev_set(saved_dev);
}

}  /* namespace */

std::unique_ptr<ExpertTail> make_gpu_tail(const GpuTailConfig& cfg) {
    auto t = std::make_unique<GpuTail>(cfg);
    if (!t->open()) return nullptr;
    return t;
}

}  /* namespace rad */
