/* gdp_recurrent_update's anchor form (rad_gdp_anchor.h) on the card: libgeneric's exported launcher
 * (gen_rad_gdp_recurrent_update), or another library's given as the second argument.
 *
 * A speculative decode of two sequences in one launch a step: ragged verify windows (1 to 14 rows,
 * the record block's whole capacity), the drafts past each window's accepted prefix fed other
 * inputs (a rejected draft is another token), num_accepted the previous step's acceptance, the
 * state laid out as the core lays out a speculating LINEAR group (two copies a sequence, six
 * state_idx columns). Every accepted row's output must be bit for bit the one the same kernel
 * gives when the stream runs one token a launch (per-candidate, one slot): the replay applies a
 * record with the token pass's arithmetic, so speculation changes no output bit of this op. The
 * one-token run is also held to the recurrence in double. At the model's head (K 128, V 64, U 3,
 * six heads a TP4 rank: the row-split kernel and its replay launch) and at K 192 (the LDS
 * fallback kernel, replay and tokens in one launch). */
#include "rad_abi.h"
#include "rad_gdp_anchor.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Fn = int (*)(const RadArgs*, RadStream);

namespace {

int failures = 0;

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::launch;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::require_hip_device;
using rad_devtest::tens;

uint16_t bf16(float f) { return rad_f32_to_bf16(f); }
float fbf16(uint16_t b) { return rad_bf16_to_f32(b); }

struct Rng {
    uint32_t s;
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float)((int)(s >> 9) % 2001 - 1000) / 500.0f;
    }
};

/* One token's inputs, bf16 as the model's projection writes them. */
struct Row {
    std::vector<uint16_t> x, a, b;
};

struct Geo {
    int64_t H, K, V, U;
    int64_t conv() const { return H * (K + U * K + U * V); }
};

Row draw(const Geo& g, Rng& r) {
    Row w;
    for (int64_t i = 0; i < g.conv(); ++i) w.x.push_back(bf16(r.next()));
    for (int64_t i = 0; i < g.H; ++i) w.a.push_back(bf16(r.next()));
    for (int64_t i = 0; i < g.H * g.U; ++i) w.b.push_back(bf16(r.next()));
    return w;
}

/* The recurrence in double for one token on state S [H, V, K]; the output row [H * V]. */
std::vector<double> ref_token(const Geo& g, const Row& w, const std::vector<float>& alog,
                              const std::vector<float>& dtb, std::vector<double>& S) {
    const int64_t H = g.H, K = g.K, V = g.V, U = g.U;
    std::vector<double> o((size_t)(H * V)), kn((size_t)K);
    for (int64_t h = 0; h < H; ++h) {
        const double sp = (double)fbf16(w.a[(size_t)h]) + dtb[(size_t)h];
        const double soft = sp > 20.0 ? sp : std::log1p(std::exp(sp));
        const double dec = std::exp(-std::exp((double)alog[(size_t)h]) * soft);
        double* Sh = S.data() + h * V * K;
        for (int64_t i = 0; i < V * K; ++i) Sh[i] *= dec;
        for (int64_t j = 0; j < U; ++j) {
            const int64_t kc = H * K + (h * U + j) * K, vc = H * K + H * U * K + (h * U + j) * V;
            double ss = 0;
            for (int64_t d = 0; d < K; ++d) ss += (double)fbf16(w.x[(size_t)(kc + d)]) * fbf16(w.x[(size_t)(kc + d)]);
            const double ik = 1.0 / std::sqrt(ss + 1e-6);
            for (int64_t d = 0; d < K; ++d) kn[(size_t)d] = fbf16(w.x[(size_t)(kc + d)]) * ik;
            const double beta = 1.0 / (1.0 + std::exp(-(double)fbf16(w.b[(size_t)(h * U + j)])));
            for (int64_t e = 0; e < V; ++e) {
                double pred = 0;
                for (int64_t d = 0; d < K; ++d) pred += Sh[e * K + d] * kn[(size_t)d];
                const double u = beta * ((double)fbf16(w.x[(size_t)(vc + e)]) - pred);
                for (int64_t d = 0; d < K; ++d) Sh[e * K + d] += u * kn[(size_t)d];
            }
        }
        double ss = 0;
        for (int64_t d = 0; d < K; ++d) ss += (double)fbf16(w.x[(size_t)(h * K + d)]) * fbf16(w.x[(size_t)(h * K + d)]);
        const double iq = 1.0 / std::sqrt(ss + 1e-6), sc = 1.0 / std::sqrt((double)K);
        for (int64_t e = 0; e < V; ++e) {
            double acc = 0;
            for (int64_t d = 0; d < K; ++d) acc += Sh[e * K + d] * fbf16(w.x[(size_t)(h * K + d)]) * iq * sc;
            o[(size_t)(h * V + e)] = acc;
        }
    }
    return o;
}

/* One launch over `rows` (cu split given), returning the bf16 output words. */
std::vector<uint16_t> run(Fn fn, const Geo& g, const std::vector<const Row*>& rows,
                          const std::vector<int32_t>& cu, Device<float>& st, int64_t slots,
                          const std::vector<int32_t>& sidx, int64_t width,
                          const std::vector<int32_t>& nacc, Device<float>& alog, Device<float>& dtb,
                          const char* form, int* rc) {
    const int64_t M = (int64_t)rows.size(), N = (int64_t)cu.size() - 1, C = g.conv();
    std::vector<uint16_t> xh, ah, bh;
    for (const Row* r : rows) {
        xh.insert(xh.end(), r->x.begin(), r->x.end());
        ah.insert(ah.end(), r->a.begin(), r->a.end());
        bh.insert(bh.end(), r->b.begin(), r->b.end());
    }
    Device<uint16_t> dx(xh), da(ah), db(bh), dout(std::vector<uint16_t>((size_t)(M * g.H * g.V), 0));
    Device<int32_t> dsi(sidx), dna(nacc), dcu(cu);
    std::vector<RadParam> ps = { pint("M", M), pint("head_k", g.K), pint("head_v", g.V),
                                 pint("num_householder", g.U), pf64("scale", 1.0 / std::sqrt((double)g.K)),
                                 pf64("l2_eps", 1e-6), pf64("softplus_thr", 20.0) };
    if (form) ps.push_back(pstr("state_form", form));
    std::vector<RadTensor> ts = {
        tens(dx.p, RAD_BF16, { M, C }), tens(da.p, RAD_BF16, { M, g.H }), tens(db.p, RAD_BF16, { M, g.H * g.U }),
        tens(alog.p, RAD_F32, { g.H }), tens(dtb.p, RAD_F32, { g.H }),
        tens(st.p, RAD_F32, { slots, g.H, g.V, g.K }), tens(dsi.p, RAD_I32, { N, width }),
        tens(dna.p, RAD_I32, { N }), tens(dcu.p, RAD_I32, { N + 1 }),
        tens(dout.p, RAD_BF16, { M, g.H * g.V }) };
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    *rc = fn(&a, nullptr);
    hipcheck(hipDeviceSynchronize());
    return dout.get();
}

void run_geometry(Fn fn, const char* what, Geo g) {
    const int64_t P = 40, HVK = g.H * g.V * g.K;
    if (rad_gdp_anchor_tmax(g.K, g.V, g.U) < 14) {
        std::printf("  %-36s record block holds %lld < 14  FAIL\n", what,
                    (long long)rad_gdp_anchor_tmax(g.K, g.V, g.U));
        ++failures;
        return;
    }
    Rng rng{ 0xA1C40u + (uint32_t)g.K };
    std::vector<Row> truth[2];
    for (int s = 0; s < 2; ++s)
        for (int64_t p = 0; p < P; ++p) truth[s].push_back(draw(g, rng));
    std::vector<float> s0[2];
    for (int s = 0; s < 2; ++s)
        for (int64_t i = 0; i < HVK; ++i) s0[s].push_back(0.05f * rng.next());
    std::vector<float> alog_h, dtb_h;
    for (int64_t h = 0; h < g.H; ++h) { alog_h.push_back(-0.5f + 0.1f * (float)h); dtb_h.push_back(0.3f * rng.next()); }
    Device<float> alog(alog_h), dtb(dtb_h);

    /* One token a launch, per-candidate, one slot; and the recurrence in double beside it. */
    std::vector<std::vector<uint16_t>> seq[2];
    double worst_ref = 0;
    bool ref_ok = true;
    for (int s = 0; s < 2; ++s) {
        Device<float> st(s0[s]);
        std::vector<double> S(s0[s].begin(), s0[s].end());
        for (int64_t p = 0; p < P; ++p) {
            int rc = 0;
            seq[s].push_back(run(fn, g, { &truth[s][(size_t)p] }, { 0, 1 }, st, 1, { 0 }, 1, { 1 },
                                 alog, dtb, nullptr, &rc));
            if (rc != RAD_OK) { std::printf("  %-36s per-candidate launch %d  FAIL\n", what, rc); ++failures; return; }
            const std::vector<double> want = ref_token(g, truth[s][(size_t)p], alog_h, dtb_h, S);
            double scale = 0;
            for (double v : want) scale = std::max(scale, std::fabs(v));
            for (size_t e = 0; e < want.size(); ++e) {
                const double err = std::fabs((double)fbf16(seq[s].back()[e]) - want[e]);
                worst_ref = std::max(worst_ref, err / (scale + 1e-6));
                if (err > 1e-2 * scale + 1e-3) ref_ok = false;
            }
        }
    }

    /* The anchor: slots 0/1 the anchors, 2/3 the records, six columns a row. */
    std::vector<float> sh((size_t)(4 * HVK), 0.0f);
    for (int s = 0; s < 2; ++s) std::copy(s0[s].begin(), s0[s].end(), sh.begin() + s * HVK);
    Device<float> st(sh);
    const std::vector<int32_t> sidx = { 0, 0, 0, 2, 2, 2, 1, 1, 1, 3, 3, 3 };
    const int64_t plan[][4] = {
        { 4, 1, 2, 2 }, { 4, 4, 3, 1 }, { 2, 2, 4, 4 }, { 3, 1, 1, 1 },
        { 4, 3, 14, 6 }, { 1, 1, 2, 1 }, { 14, 14, 3, 2 }, { 4, 2, 1, 1 },
    };
    Rng junk{ 0x5EEDu };
    std::vector<Row> garbage;
    int64_t cur[2] = { 0, 0 }, prev[2] = { 1, 1 }, checked = 0, differ = 0;
    for (const auto& pl : plan) {
        const int64_t w[2] = { pl[0], pl[2] }, acc[2] = { pl[1], pl[3] };
        garbage.clear();
        garbage.reserve(32);
        std::vector<const Row*> rows;
        for (int s = 0; s < 2; ++s)
            for (int64_t i = 0; i < w[s]; ++i) {
                if (i < acc[s]) rows.push_back(&truth[s][(size_t)(cur[s] + i)]);
                else { garbage.push_back(draw(g, junk)); rows.push_back(nullptr); }
            }
        for (size_t r = 0, k = 0; r < rows.size(); ++r)
            if (!rows[r]) rows[r] = &garbage[k++];
        int rc = 0;
        const std::vector<uint16_t> o =
            run(fn, g, rows, { 0, (int32_t)w[0], (int32_t)(w[0] + w[1]) }, st, 4, sidx, 6,
                { (int32_t)prev[0], (int32_t)prev[1] }, alog, dtb, "anchor", &rc);
        if (rc != RAD_OK) { std::printf("  %-36s anchor launch %d  FAIL\n", what, rc); ++failures; return; }
        int64_t r = 0;
        for (int s = 0; s < 2; ++s) {
            for (int64_t i = 0; i < w[s]; ++i, ++r) {
                if (i >= acc[s]) continue;
                const std::vector<uint16_t>& want = seq[s][(size_t)(cur[s] + i)];
                differ += std::memcmp(o.data() + r * g.H * g.V, want.data(),
                                      (size_t)(g.H * g.V) * sizeof(uint16_t)) != 0;
                ++checked;
            }
            cur[s] += acc[s];
            prev[s] = acc[s];
        }
    }
    const bool ok = ref_ok && checked == 46 && differ == 0;
    std::printf("  %-36s %lld accepted rows, %lld not bit-identical; one-token run vs double %.2e  %s\n",
                what, (long long)checked, (long long)differ, worst_ref, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s libgeneric.so [entry]\n", argv[0]); return 77; }
    if (int skip = require_hip_device(argv[1])) return skip;
    const char* entry = argc > 2 ? argv[2] : "gen_rad_gdp_recurrent_update";
    KernelPlugin plug;
    if (!plug.open_raw(argv[1])) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    auto fn = plug.sym<Fn>(entry);
    if (!fn) { std::fprintf(stderr, "dlsym %s: %s\n", entry, dlerror()); return 1; }

    std::printf("gdp_recurrent_update anchor form on the card:\n");
    run_geometry(fn, "K128 V64 U3, 6 heads (row split)", Geo{ 6, 128, 64, 3 });
    run_geometry(fn, "K192 V64 U3, 2 heads (LDS fallback)", Geo{ 2, 192, 64, 3 });
    std::printf("gdp_recurrent_update anchor form on the card: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
