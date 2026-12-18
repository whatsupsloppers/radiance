/* NemoChonk's sparse-attention step, old form against new, at one rank's shapes: the lightning
 * indexer (query quantiser, head weights, scoring, top-2048 select) and the attention core, as the
 * nemochonk plugin issues them before and after the unpadded rows.
 *
 *   old: the indexer's 4 heads padded to 16 (fill + copy of the query, quant_act_fp8 over 2048,
 *        fill + cast of the head weights), dsa_token_score_fp8 at heads 16, dsa_token_select_i32,
 *        and mla_attn_sparse_bf16 at latent 512 over a zero-padded query (fill, a copy a head in,
 *        a copy a head out)
 *   new: quant_act_fp8 over 512, the head weights cast, dsa_token_score_fp8_h4 at heads 4,
 *        dsa_token_select_nemo_i32 (its scratch handed over), mqa_attn_sparse_h256_bf16
 *
 * One sequence of M rows ending a ctx-token context (positions ctx - M .. ctx - 1); scoring and
 * selection in slices of the plugin's score plane (BENCH_SCORE_ROWS rows, 128 at max_ctx 262144),
 * the attention over all M rows at once. Each stage is checked old against new first: score planes
 * and slots bit for bit, the attention output by its largest difference (the two cores round p
 * differently), and with BENCH_REF=libref.so the new attention against libref's mqa_attn_sparse on
 * up to 8 rows. Times are device time per call (hipEvent over back-to-back launches, the least of
 * three interleaved rounds after a sustained warm-up), so they include the launch gaps of an
 * unchained queue.
 *
 *   usage: nemochonk_dsa_bench libr4d.so [ctx,...] [M,...]
 *          (libgeneric.so beside libr4d.so serves fill and cast; BENCH_HEADS sets the attention
 *          heads a rank, default 4 = 16 / TP4)
 */
#include "rad_abi.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace {

using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;

constexpr int64_t BS = 16, TOPK = 2048, IH = 4, IHP = 16, ID = 128, CROW = 132, HD = 256;

RadTensor ten(void* p, uint32_t dt, std::vector<int64_t> shape, int64_t row_pitch = 0) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    if (row_pitch > 0 && t.rank == 2) t.stride[0] = row_pitch;
    return t;
}

struct Call {
    const RadKernelInfo* k = nullptr;
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    void* scratch = nullptr;
    int64_t scratch_bytes = 0;
    int operator()() const {
        RadArgs a{};
        a.t = const_cast<RadTensor*>(t.data());
        a.n_t = (int)t.size();
        a.p = const_cast<RadParam*>(p.data());
        a.n_p = (int)p.size();
        a.scratch = scratch;
        a.scratch_bytes = scratch_bytes;
        return k->launch(&a, nullptr);
    }
};

int64_t scratch_of(const RadKernelInfo* k, const std::vector<RadParam>& p) {
    if (!k->scratch) return 0;
    RadArgs a{};
    a.p = const_cast<RadParam*>(p.data());
    a.n_p = (int)p.size();
    return k->scratch(&a);
}

struct Timer {
    hipEvent_t a, b;
    Timer() { hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b)); }
    ~Timer() { (void)hipEventDestroy(a); (void)hipEventDestroy(b); }
    /* f once to warm, then about 0.25 s of back-to-back f (3..400 runs), us per run */
    double us(const std::function<int()>& f) {
        if (f() != RAD_OK) return -1;
        hipcheck(hipDeviceSynchronize());
        hipcheck(hipEventRecord(a, nullptr));
        if (f() != RAD_OK) return -1;
        hipcheck(hipEventRecord(b, nullptr));
        hipcheck(hipEventSynchronize(b));
        float ms = 0;
        hipcheck(hipEventElapsedTime(&ms, a, b));
        const int it = std::max(3, std::min(400, (int)(250.0 / std::max(ms, 1e-3f))));
        hipcheck(hipEventRecord(a, nullptr));
        for (int i = 0; i < it; ++i) f();
        hipcheck(hipEventRecord(b, nullptr));
        hipcheck(hipEventSynchronize(b));
        hipcheck(hipEventElapsedTime(&ms, a, b));
        return 1000.0 * ms / it;
    }
};

void* dalloc(size_t n, std::vector<void*>& pool) {
    void* d = nullptr;
    hipcheck(hipMalloc(&d, n + 256), "malloc");
    hipcheck(hipMemset(d, 0, n + 256), "memset");
    pool.push_back(d);
    return d;
}
template <class T> T* dup(const std::vector<T>& h, std::vector<void*>& pool) {
    T* d = (T*)dalloc(h.size() * sizeof(T), pool);
    hipcheck(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "h2d");
    return d;
}
template <class T> std::vector<T> dget(const void* d, size_t n) {
    std::vector<T> h(n);
    hipcheck(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "d2h");
    return h;
}

uint32_t g_rng = 0x9e3779b9u;
inline uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
inline float urand() { return (float)(rnd() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s libr4d.so [ctx,...] [M,...]\n", argv[0]);
        return 2;
    }
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d;
    if (!r4d.open(argv[1])) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    const int64_t HA = std::getenv("BENCH_HEADS") ? std::atoll(std::getenv("BENCH_HEADS")) : 4;
    const int64_t SROWS = std::getenv("BENCH_SCORE_ROWS") ? std::atoll(std::getenv("BENCH_SCORE_ROWS")) : 128;
    KernelPlugin ref;
    const RadKernelInfo* ref_mqa = nullptr;
    if (const char* rp = std::getenv("BENCH_REF")) {
        if (!ref.open(rp, false) || !(ref_mqa = ref.row("ref_mqa_attn_sparse"))) {
            std::fprintf(stderr, "BENCH_REF: no ref_mqa_attn_sparse in %s\n", rp);
            return 1;
        }
    }
    const char* names[] = { "dsa_token_score_fp8", "dsa_token_score_fp8_h4", "dsa_token_select_i32",
                            "dsa_token_select_nemo_i32", "mla_attn_sparse_bf16",
                            "mqa_attn_sparse_h256_bf16", "quant_act_fp8", "fill_bf16", "fill_f32",
                            "cast_bf16_bf16", "cast_bf16_f32" };
    const RadKernelInfo* K[11];
    for (int i = 0; i < 11; ++i)
        if (!(K[i] = r4d.row(names[i]))) { std::fprintf(stderr, "row %s missing\n", names[i]); return 1; }
    const RadKernelInfo *k_s16 = K[0], *k_s4 = K[1], *k_selg = K[2], *k_seln = K[3], *k_mla = K[4],
                        *k_mqa = K[5], *k_q = K[6], *k_fb = K[7], *k_ff = K[8], *k_cb = K[9],
                        *k_cf = K[10];

    auto parse = [](const char* s, std::vector<int64_t>& out) {
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) out.push_back(std::atoll(tok.c_str()));
    };
    std::vector<int64_t> ctxs = { 4096, 32768, 131072, 262144 }, Ms = { 1, 2, 4, 8, 2048 };
    if (argc > 2) { ctxs.clear(); parse(argv[2], ctxs); }
    if (argc > 3) { Ms.clear(); parse(argv[3], Ms); }

    std::printf("one rank: %lld attention heads x %lld, indexer %lld heads x %lld (old: padded to %lld), "
                "top %lld, score plane %lld rows\n", (long long)HA, (long long)HD, (long long)IH,
                (long long)ID, (long long)IHP, (long long)TOPK, (long long)SROWS);
    std::printf("%7s %5s | %-26s | %-26s | %-26s | %-26s | %s\n", "ctx", "M", "prep us old -> new",
                "score us old -> new", "select us old -> new", "attn us old -> new",
                "total us old -> new  (checks)");
    Timer tm;
    for (int64_t ctx : ctxs) {
        if (ctx % BS) { std::printf("ctx %lld: not a multiple of %lld\n", (long long)ctx, (long long)BS); continue; }
        std::vector<void*> cpool;
        const int64_t blocks = ctx / BS, pages = blocks + 1;
        g_rng = 0x1234567u + (uint32_t)ctx;
        /* the index cache: E4M3 keys and a power-of-two scale a token; the core cache: bf16 [K | V] */
        std::vector<uint8_t> icache((size_t)(pages * BS * CROW));
        for (int64_t s = 0; s < pages * BS; ++s) {
            uint8_t* p = icache.data() + s * CROW;
            for (int64_t d = 0; d < ID; ++d) p[d] = rad_f32_to_fp8e4m3(urand() * 200.0f);
            const float sc = std::ldexp(1.0f, -(int)(s % 5) - 6);
            std::memcpy(p + ID, &sc, 4);
        }
        uint8_t* d_ic = dup(icache, cpool);
        std::vector<uint16_t> kvh((size_t)(pages * BS * 2 * HD));
        for (auto& v : kvh) v = rad_f32_to_bf16(urand());
        uint16_t* d_kv = dup(kvh, cpool);
        std::vector<int32_t> bt((size_t)blocks);
        for (int64_t b = 0; b < blocks; ++b) bt[(size_t)b] = (int32_t)((b * 7 + 3) % pages);
        int32_t* d_bt = dup(bt, cpool);

        for (int64_t M : Ms) {
            if (M > ctx) continue;
            std::vector<void*> pool;
            g_rng = 0x7654321u + (uint32_t)(ctx * 31 + M);
            const int64_t rc = std::min(M, SROWS), chunks = (M + rc - 1) / rc;
            std::vector<int32_t> pos((size_t)M);
            for (int64_t r = 0; r < M; ++r) pos[(size_t)r] = (int32_t)(ctx - M + r);
            int32_t* d_pos = dup(pos, pool);
            const std::vector<int32_t> cu = { 0, (int32_t)M };
            int32_t* d_cu = dup(cu, pool);
            /* inputs: the indexer query (bf16, 4 x 128), its head weights (bf16), the attention q */
            std::vector<uint16_t> qraw((size_t)(M * IH * ID)), gbf((size_t)(M * IH)), qa((size_t)(M * HA * HD));
            for (auto& v : qraw) v = rad_f32_to_bf16(urand() * 4.0f);
            for (auto& v : gbf) v = rad_f32_to_bf16(urand());
            for (auto& v : qa) v = rad_f32_to_bf16(urand() * 0.5f);
            uint16_t* d_qraw = dup(qraw, pool);
            uint16_t* d_gbf = dup(gbf, pool);
            uint16_t* d_qa = dup(qa, pool);
            /* old buffers */
            void* d_qpad = dalloc((size_t)(M * IHP * ID * 2), pool);
            void* d_qq16 = dalloc((size_t)(M * IHP * ID), pool);
            void* d_qs16 = dalloc((size_t)(M * IHP * 4), pool);
            void* d_g16 = dalloc((size_t)(M * IHP * 4), pool);
            void* d_pl_o = dalloc((size_t)(rc * ctx * 4), pool);
            void* d_sl_o = dalloc((size_t)(M * TOPK * 4), pool);
            void* d_ln_o = dalloc((size_t)(M * 4), pool);
            void* d_apad = dalloc((size_t)(M * HA * 2 * HD * 2), pool);
            void* d_apo = dalloc((size_t)(M * HA * 2 * HD * 2), pool);
            void* d_o_o = dalloc((size_t)(M * HA * HD * 2), pool);
            /* new buffers */
            void* d_qq4 = dalloc((size_t)(M * IH * ID), pool);
            void* d_qs4 = dalloc((size_t)(M * IH * 4), pool);
            void* d_g4 = dalloc((size_t)(M * IH * 4), pool);
            void* d_pl_n = dalloc((size_t)(rc * ctx * 4), pool);
            void* d_sl_n = dalloc((size_t)(M * TOPK * 4), pool);
            void* d_ln_n = dalloc((size_t)(M * 4), pool);
            void* d_o_n = dalloc((size_t)(M * HA * HD * 2), pool);

            const RadTensor kvI = ten(d_ic, RAD_U8, { pages, 1, BS, CROW });
            const RadTensor kvA = ten(d_kv, RAD_BF16, { pages, 1, BS, 2 * HD });
            const RadTensor tbt = ten(d_bt, RAD_I32, { 1, blocks });
            const RadTensor tcu = ten(d_cu, RAD_I32, { 2 });

            /* ---- old: the padded indexer */
            std::vector<Call> old_prep = {
                { k_fb, { ten(d_qpad, RAD_BF16, { M, IHP * ID }) },
                  { pint("M", M), pint("n", IHP * ID), pstr("dtype", "bf16"), pf64("value", 0.0) } },
                { k_cb, { ten(d_qraw, RAD_BF16, { M, IH * ID }), ten(d_qpad, RAD_BF16, { M, IH * ID }, IHP * ID) },
                  { pint("M", M), pint("n", IH * ID), pstr("from", "bf16"), pstr("to", "bf16") } },
                { k_q, { ten(d_qpad, RAD_BF16, { M, IHP * ID }), ten(d_qq16, RAD_F8E4M3, { M, IHP * ID }),
                         ten(d_qs16, RAD_F32, { M, IHP }) },
                  { pint("M", M), pint("n", IHP * ID), pint("group", ID), pstr("dtype", "bf16"), pint("ue8m0", 1) } },
                { k_ff, { ten(d_g16, RAD_F32, { M, IHP }) },
                  { pint("M", M), pint("n", IHP), pstr("dtype", "f32"), pf64("value", 0.0) } },
                { k_cf, { ten(d_gbf, RAD_BF16, { M, IH }), ten(d_g16, RAD_F32, { M, IH }, IHP) },
                  { pint("M", M), pint("n", IH), pstr("from", "bf16"), pstr("to", "f32") } },
            };
            std::vector<Call> new_prep = {
                { k_q, { ten(d_qraw, RAD_BF16, { M, IH * ID }), ten(d_qq4, RAD_F8E4M3, { M, IH * ID }),
                         ten(d_qs4, RAD_F32, { M, IH }) },
                  { pint("M", M), pint("n", IH * ID), pint("group", ID), pstr("dtype", "bf16"), pint("ue8m0", 1) } },
                { k_cf, { ten(d_gbf, RAD_BF16, { M, IH }), ten(d_g4, RAD_F32, { M, IH }) },
                  { pint("M", M), pint("n", IH), pstr("from", "bf16"), pstr("to", "f32") } },
            };
            /* ---- score and select, a plane slice at a time */
            auto score_call = [&](bool nw, int64_t c) {
                const int64_t r0 = c * rc, rn = std::min(rc, M - r0), H = nw ? IH : IHP;
                char* q = (char*)(nw ? d_qq4 : d_qq16) + r0 * H * ID;
                char* qs = (char*)(nw ? d_qs4 : d_qs16) + r0 * H * 4;
                char* g = (char*)(nw ? d_g4 : d_g16) + r0 * H * 4;
                Call k{ nw ? k_s4 : k_s16,
                        { ten(q, RAD_F8E4M3, { rn, H * ID }), ten(qs, RAD_F32, { rn, H }),
                          ten(g, RAD_F32, { rn, H }), kvI, tbt, ten(d_pos + r0, RAD_I32, { rn }), tcu,
                          ten(nw ? d_pl_n : d_pl_o, RAD_F32, { rn, ctx }), RadTensor{} },
                        { pint("M", rn), pint("n", ID), pint("heads", H), pint("window", 0),
                          pint("block_size", BS), pint("seqs", 1), pstr("dtype", "fp8_e4m3") } };
                return k;
            };
            /* cu rebased per slice as the plugin's cu_part does for a one-sequence step: rows r0..
             * of the step are rows 0.. of the slice */
            std::vector<int32_t*> d_cus((size_t)chunks);
            for (int64_t c = 0; c < chunks; ++c) {
                const int64_t r0 = c * rc;
                d_cus[(size_t)c] = dup(std::vector<int32_t>{ (int32_t)-r0, (int32_t)(M - r0) }, pool);
            }
            auto fix_cu = [&](Call& k, int64_t c) { k.t[6] = ten(d_cus[(size_t)c], RAD_I32, { 2 }); };
            const std::vector<RadParam> lp_n = { pint("M", rc), pint("topk", TOPK), pint("window", 0),
                                                 pint("block_size", BS), pint("seqs", 1) };
            const int64_t sel_scr = scratch_of(k_seln, lp_n);
            void* d_sel_scr = sel_scr > 0 ? dalloc((size_t)sel_scr, pool) : nullptr;
            auto select_call = [&](bool nw, int64_t c) {
                const int64_t r0 = c * rc, rn = std::min(rc, M - r0);
                Call k{ nw ? k_seln : k_selg,
                        { ten(nw ? d_pl_n : d_pl_o, RAD_F32, { rn, ctx }), tbt,
                          ten(d_pos + r0, RAD_I32, { rn }), ten(d_cus[(size_t)c], RAD_I32, { 2 }),
                          ten((char*)(nw ? d_sl_n : d_sl_o) + r0 * TOPK * 4, RAD_I32, { rn, TOPK }),
                          ten((char*)(nw ? d_ln_n : d_ln_o) + r0 * 4, RAD_I32, { rn }) },
                        { pint("M", rn), pint("topk", TOPK), pint("window", 0), pint("block_size", BS),
                          pint("seqs", 1) } };
                if (nw) { k.scratch = d_sel_scr; k.scratch_bytes = sel_scr; }
                return k;
            };
            std::vector<Call> sc_o, sc_n, se_o, se_n;
            for (int64_t c = 0; c < chunks; ++c) {
                sc_o.push_back(score_call(false, c)); fix_cu(sc_o.back(), c);
                sc_n.push_back(score_call(true, c)); fix_cu(sc_n.back(), c);
                se_o.push_back(select_call(false, c));
                se_n.push_back(select_call(true, c));
            }
            /* ---- attention: old = pad, mla at latent 512, extract; new = mqa in place */
            const std::vector<RadParam> mla_p = { pint("M", M), pint("heads", HA), pint("latent_dim", 2 * HD),
                                                  pint("rope_dim", 0), pint("block_size", BS),
                                                  pf64("scale", 1.0 / 16.0), pstr("dtype", "bf16"),
                                                  pstr("kv_dtype", "bf16") };
            const std::vector<RadParam> mqa_p = { pint("M", M), pint("heads", HA), pint("head_dim", HD),
                                                  pint("block_size", BS), pf64("scale", 1.0 / 16.0),
                                                  pstr("dtype", "bf16"), pstr("kv_dtype", "bf16") };
            const int64_t mla_scr = scratch_of(k_mla, mla_p), mqa_scr = scratch_of(k_mqa, mqa_p);
            void* d_mla_scr = mla_scr > 0 ? dalloc((size_t)mla_scr, pool) : nullptr;
            void* d_mqa_scr = mqa_scr > 0 ? dalloc((size_t)mqa_scr, pool) : nullptr;
            std::vector<Call> attn_o;
            attn_o.push_back({ k_fb, { ten(d_apad, RAD_BF16, { M, HA * 2 * HD }) },
                               { pint("M", M), pint("n", HA * 2 * HD), pstr("dtype", "bf16"), pf64("value", 0.0) } });
            for (int64_t h = 0; h < HA; ++h)
                attn_o.push_back({ k_cb, { ten((char*)d_qa + h * HD * 2, RAD_BF16, { M, HD }, HA * HD),
                                           ten((char*)d_apad + h * 2 * HD * 2, RAD_BF16, { M, HD }, HA * 2 * HD) },
                                   { pint("M", M), pint("n", HD), pstr("from", "bf16"), pstr("to", "bf16") } });
            {
                Call mla{ k_mla, { ten(d_apad, RAD_BF16, { M, HA * 2 * HD }), RadTensor{}, kvA,
                                   ten(d_sl_o, RAD_I32, { M, TOPK }), ten(d_ln_o, RAD_I32, { M }), RadTensor{},
                                   ten(d_apo, RAD_BF16, { M, HA * 2 * HD }) }, mla_p };
                mla.scratch = d_mla_scr; mla.scratch_bytes = mla_scr;
                attn_o.push_back(mla);
            }
            const size_t mla_at = attn_o.size() - 1;
            for (int64_t h = 0; h < HA; ++h)
                attn_o.push_back({ k_cb, { ten((char*)d_apo + (h * 2 * HD + HD) * 2, RAD_BF16, { M, HD }, HA * 2 * HD),
                                           ten((char*)d_o_o + h * HD * 2, RAD_BF16, { M, HD }, HA * HD) },
                                   { pint("M", M), pint("n", HD), pstr("from", "bf16"), pstr("to", "bf16") } });
            Call mqa{ k_mqa, { ten(d_qa, RAD_BF16, { M, HA * HD }), kvA, ten(d_sl_n, RAD_I32, { M, TOPK }),
                               ten(d_ln_n, RAD_I32, { M }), ten(d_o_n, RAD_BF16, { M, HA * HD }) }, mqa_p };
            mqa.scratch = d_mqa_scr; mqa.scratch_bytes = mqa_scr;

            auto run_all = [](const std::vector<Call>& v) {
                for (const Call& k : v) { const int r = k(); if (r != RAD_OK) return r; }
                return (int)RAD_OK;
            };

            /* ---- checks: planes and slots bit for bit, a slice at a time; the attention output */
            int err = run_all(old_prep);
            if (!err) err = run_all(new_prep);
            int64_t plane_diff = 0, slot_diff = 0;
            auto fnv = [](const void* p, size_t n) {
                uint64_t h = 1469598103934665603ull;
                for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
                return h;
            };
            std::vector<uint64_t> plane_hash((size_t)chunks, 0);
            for (int64_t c = 0; c < chunks && !err; ++c) {
                const int64_t rn = std::min(rc, M - c * rc);
                if ((err = sc_o[(size_t)c]()) || (err = sc_n[(size_t)c]())) break;
                hipcheck(hipDeviceSynchronize(), "sync");
                const auto po = dget<uint32_t>(d_pl_o, (size_t)(rn * ctx));
                const auto pn = dget<uint32_t>(d_pl_n, (size_t)(rn * ctx));
                /* The padded call normalises by 1/sqrt(16 * 128), exactly half the 4-head
                 * 1/sqrt(4 * 128) (sqrt and the quotient are correctly rounded, so the factor is
                 * exactly 2): old * 2 must equal new bit for bit, and the order, hence the
                 * selection, is the same. */
                for (size_t i = 0; i < po.size(); ++i) {
                    float f;
                    std::memcpy(&f, &po[i], 4);
                    f *= 2.0f;
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    plane_diff += u != pn[i];
                }
                plane_hash[(size_t)c] = fnv(pn.data(), pn.size() * 4);
                if ((err = se_o[(size_t)c]()) || (err = se_n[(size_t)c]())) break;
            }
            hipcheck(hipDeviceSynchronize(), "sync");
            const auto so = dget<int32_t>(d_sl_o, (size_t)(M * TOPK)), sn = dget<int32_t>(d_sl_n, (size_t)(M * TOPK));
            const auto lo = dget<int32_t>(d_ln_o, (size_t)M), ln = dget<int32_t>(d_ln_n, (size_t)M);
            for (size_t i = 0; i < so.size(); ++i) slot_diff += so[i] != sn[i];
            for (size_t i = 0; i < lo.size(); ++i) slot_diff += lo[i] != ln[i];
            if (!err) err = run_all(attn_o);
            if (!err) err = mqa();
            hipcheck(hipDeviceSynchronize(), "sync");
            if (err) {
                std::printf("%7lld %5lld | launch failed: %d\n", (long long)ctx, (long long)M, err);
                for (void* p : pool) (void)hipFree(p);
                continue;
            }
            const auto oo = dget<uint16_t>(d_o_o, (size_t)(M * HA * HD)), on = dget<uint16_t>(d_o_n, (size_t)(M * HA * HD));
            float attn_maxd = 0.0f;
            int64_t attn_bits = 0;
            for (size_t i = 0; i < oo.size(); ++i) {
                attn_bits += oo[i] != on[i];
                attn_maxd = std::max(attn_maxd, std::fabs(rad_bf16_to_f32(oo[i]) - rad_bf16_to_f32(on[i])));
            }
            /* the new path again, from its inputs: every plane, slot and output bit must repeat */
            int64_t repeat_diff = 0;
            {
                hipcheck(hipMemset(d_o_n, 0x5a, (size_t)(M * HA * HD * 2)), "memset");
                hipcheck(hipMemset(d_sl_n, 0x5a, (size_t)(M * TOPK * 4)), "memset");
                if (!err) err = run_all(new_prep);
                for (int64_t c = 0; c < chunks && !err; ++c) {
                    const int64_t rn = std::min(rc, M - c * rc);
                    if ((err = sc_n[(size_t)c]())) break;
                    hipcheck(hipDeviceSynchronize(), "sync");
                    const auto pn = dget<uint32_t>(d_pl_n, (size_t)(rn * ctx));
                    repeat_diff += fnv(pn.data(), pn.size() * 4) != plane_hash[(size_t)c];
                    if ((err = se_n[(size_t)c]())) break;
                }
                if (!err) err = mqa();
                hipcheck(hipDeviceSynchronize(), "sync");
                const auto sn2 = dget<int32_t>(d_sl_n, (size_t)(M * TOPK));
                const auto ln2 = dget<int32_t>(d_ln_n, (size_t)M);
                const auto on2 = dget<uint16_t>(d_o_n, (size_t)(M * HA * HD));
                for (size_t i = 0; i < sn2.size(); ++i) repeat_diff += sn2[i] != sn[i];
                for (size_t i = 0; i < ln2.size(); ++i) repeat_diff += ln2[i] != ln[i];
                for (size_t i = 0; i < on2.size(); ++i) repeat_diff += on2[i] != on[i];
            }
            std::string refmsg;
            if (ref_mqa) {
                /* libref on the first rows (up to 8), the same slots, against the new output */
                const int64_t R = std::min<int64_t>(M, 8);
                std::vector<uint16_t> ro((size_t)(R * HA * HD), 0);
                std::vector<RadTensor> rt = { ten(qa.data(), RAD_BF16, { R, HA * HD }),
                                              ten(kvh.data(), RAD_BF16, { pages, 1, BS, 2 * HD }),
                                              ten((void*)sn.data(), RAD_I32, { R, TOPK }),
                                              ten((void*)ln.data(), RAD_I32, { R }),
                                              ten(ro.data(), RAD_BF16, { R, HA * HD }) };
                std::vector<RadParam> rp = mqa_p;
                rp[0] = pint("M", R);
                RadArgs ra{};
                ra.t = rt.data(); ra.n_t = (int)rt.size(); ra.p = rp.data(); ra.n_p = (int)rp.size();
                const int orc = ref_mqa->launch(&ra, nullptr);
                float md = 0.0f;
                int64_t bad = 0;
                for (size_t i = 0; i < ro.size(); ++i) {
                    const float w = rad_bf16_to_f32(ro[i]), a = rad_bf16_to_f32(on[i]);
                    md = std::max(md, std::fabs(a - w));
                    bad += !(std::isfinite(a) && std::fabs(a - w) <= 2e-3f + 0.015f * std::fabs(w));
                }
                char b[160];
                std::snprintf(b, sizeof b, " libref(%lld rows): rc %d max|d| %.3g, %lld over tol",
                              (long long)R, orc, md, (long long)bad);
                refmsg = b;
            }

            /* ---- timing: a sustained warm-up so the card leaves its idle clocks, then three
             * rounds with old and new interleaved, the least time of each kept */
            {
                hipEvent_t e0, e1;
                hipcheck(hipEventCreate(&e0)); hipcheck(hipEventCreate(&e1));
                float ms = 0.0f;
                for (int w = 0; w < 1000 && ms < 400.0f; ++w) {
                    hipcheck(hipEventRecord(e0, nullptr));
                    run_all(sc_n); run_all(attn_o); mqa();
                    hipcheck(hipEventRecord(e1, nullptr));
                    hipcheck(hipEventSynchronize(e1));
                    float m1 = 0.0f;
                    hipcheck(hipEventElapsedTime(&m1, e0, e1));
                    ms += m1;
                }
                (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
            }
            double t_po = 1e30, t_pn = 1e30, t_so = 1e30, t_sn = 1e30, t_lo = 1e30, t_ln = 1e30,
                   t_ao = 1e30, t_mla = 1e30, t_an = 1e30;
            for (int round = 0; round < 3; ++round) {
                t_po = std::min(t_po, tm.us([&] { return run_all(old_prep); }));
                t_pn = std::min(t_pn, tm.us([&] { return run_all(new_prep); }));
                t_so = std::min(t_so, tm.us([&] { return run_all(sc_o); }));
                t_sn = std::min(t_sn, tm.us([&] { return run_all(sc_n); }));
                t_lo = std::min(t_lo, tm.us([&] { return run_all(se_o); }));
                t_ln = std::min(t_ln, tm.us([&] { return run_all(se_n); }));
                t_ao = std::min(t_ao, tm.us([&] { return run_all(attn_o); }));
                t_mla = std::min(t_mla, tm.us([&] { return attn_o[mla_at](); }));
                t_an = std::min(t_an, tm.us([&] { return mqa(); }));
            }
            char pb[64], sb[64], lb[64], ab[64];
            std::snprintf(pb, sizeof pb, "%9.1f -> %9.1f", t_po, t_pn);
            std::snprintf(sb, sizeof sb, "%9.1f -> %9.1f", t_so, t_sn);
            std::snprintf(lb, sizeof lb, "%9.1f -> %9.1f", t_lo, t_ln);
            std::snprintf(ab, sizeof ab, "%9.1f -> %9.1f", t_ao, t_an);
            std::printf("%7lld %5lld | %-26s | %-26s | %-26s | %-26s | %9.1f -> %9.1f  (x%.2f; "
                        "%lld slices, plane diffs (old x2 vs new) %lld, slot diffs %lld, attn max|d| %.3g in %lld of "
                        "%zu; repeat diffs %lld; mla alone %.1f; select scratch %lld B%s)\n",
                        (long long)ctx, (long long)M, pb, sb, lb, ab, t_po + t_so + t_lo + t_ao,
                        t_pn + t_sn + t_ln + t_an,
                        (t_po + t_so + t_lo + t_ao) / std::max(1e-9, t_pn + t_sn + t_ln + t_an),
                        (long long)chunks, (long long)plane_diff, (long long)slot_diff, attn_maxd,
                        (long long)attn_bits, oo.size(), (long long)repeat_diff, t_mla, (long long)sel_scr,
                        refmsg.c_str());
            std::fflush(stdout);
            for (void* p : pool) (void)hipFree(p);
        }
        for (void* p : cpool) (void)hipFree(p);
    }
    return 0;
}
