/* nemochonk_vision_test.cpp -- Mistral 5 Nano's Pixtral tower (arch/nemochonk/rad_block_vision.h),
 * its wiring into the nemochonk plugin, and mistral_common's image processor
 * (core/mm/processor.cpp, pixtral_mistral_common) as the nemochonk container's metadata selects it.
 *
 * Ported from upstream PR #1394's tests/mistrallarge5_vision_test.cpp. The fixture
 * tests/data/golden/nemochonk_vision.json is that PR's mistrallarge5_vision.json, written by
 * nemochonk-ref/golden/vision_ref.py (vLLM's pixtral.py with the consolidated interleaved-pair
 * rotary, mistral_common >= 2.0.0rc1's preprocessing): a two-layer random tower with the real
 * structure, one picture, OpenCV INTER_AREA resize cases and token counts. Checked here on libref's
 * host kernels.
 *
 * Opt-in (RAD_TEST_NEMOCHONK_VISION=1): the released tower run on host kernels for one picture,
 * its patches, tower, post-norm and embeddings dumped as raw f32 for an outside reference
 *   RAD_TEST_NEMOCHONK_SRC     the release dir (consolidated.safetensors.index.json + shards)
 *   RAD_TEST_NEMOCHONK_IMAGE   a raw RGB8 file, RAD_TEST_NEMOCHONK_WH "W,H" its size
 *   RAD_TEST_NEMOCHONK_DUMP    the output dir (pixels_bf16.bin, tower_f32.bin, post_f32.bin,
 *                              embeds_f32.bin, meta.json)
 *   RAD_TEST_NEMOCHONK_KERNELS libref (default) or libavx
 *   RAD_TEST_NEMOCHONK_LAYERS  run only the first L tower blocks (default all)
 *   RAD_TEST_NEMOCHONK_ATTN    the vision-attention option: attn_dense (default) or embed_attn
 * CTest never runs Python. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/nemochonk/nemochonk.cpp"
#include "format/safetensors.h"
#include "mm/processor.h"
#include "util/json.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

using json = rad::Json;

namespace {

/* ------------------------------------------------------------------ metadata */

/* The 72-sublayer pattern as prep_meta.py cuts it into 40 blocks (the release's params.json). */
const char* const kPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

void add_blocks(MetaKV& kv) {
    std::string ml, mt, ft, fl;
    struct B { int mix; std::string mixer, ffn; int ffn_at; };
    std::vector<B> bl;
    for (int i = 0; kPattern[i]; ++i) {
        const char c = kPattern[i];
        if (c == 'M' || c == '*') bl.push_back({ i, c == 'M' ? "gdp" : "dsa", "none", -1 });
        else if (c == '-') { bl.back().ffn = "dense"; bl.back().ffn_at = i; }
        else if (c == 'E') { bl.back().ffn = "moe"; bl.back().ffn_at = bl.back().mix; }
    }
    for (const B& b : bl) {
        auto add = [](std::string& s, const std::string& v) { s += (s.empty() ? "" : " ") + v; };
        add(ml, std::to_string(b.mix));
        add(mt, b.mixer);
        add(ft, b.ffn);
        add(fl, std::to_string(b.ffn_at));
    }
    kv.set("nemochonk.mixer_layers", ml.c_str());
    kv.set("nemochonk.mixer_types", mt.c_str());
    kv.set("nemochonk.ffn_types", ft.c_str());
    kv.set("nemochonk.ffn_layers", fl.c_str());
}

const char* const k_chonk[][2] = {
    { "model_type", "nemochonk" },
    { "nemochonk.wide_streams", "3" }, { "nemochonk.wide_max_forget", "0.10000000000000001" },
    { "nemochonk.gdp_heads", "24" }, { "nemochonk.gdp_v_heads", "24" },
    { "nemochonk.gdp_head_k", "128" }, { "nemochonk.gdp_head_v", "64" },
    { "nemochonk.gdp_householder", "3" }, { "nemochonk.gdp_conv_width", "4" },
    { "nemochonk.attn_heads", "16" }, { "nemochonk.attn_kv_heads", "1" },
    { "nemochonk.attn_head_dim", "256" }, { "nemochonk.attn_topk", "2048" },
    { "nemochonk.index_heads", "4" }, { "nemochonk.index_heads_padded", "16" },
    { "nemochonk.index_head_dim", "128" }, { "nemochonk.index_norm_eps", "9.9999999999999995e-07" },
    { "nemochonk.moe_latent", "768" }, { "nemochonk.moe_shared_width", "4096" },
    { "nemochonk.moe_clamp", "16" }, { "nemochonk.moe_route_scale", "3.1600000000000001" },
    { "nemochonk.dense_width", "12288" },
};

/* params.json's vision_encoder block as the staging config.json carries it (booleans 1/0), and
 * the vision_config pair prep_meta.py adds beside it. */
const char* const k_vision[][2] = {
    { "vision_encoder.image_token_id", "10" }, { "vision_encoder.image_break_token_id", "12" },
    { "vision_encoder.image_end_token_id", "13" }, { "vision_encoder.intermediate_size", "6144" },
    { "vision_encoder.num_hidden_layers", "30" }, { "vision_encoder.num_attention_heads", "16" },
    { "vision_encoder.mm_projector_id", "patch_merge" },
    { "vision_encoder.spatial_merge_size", "2" }, { "vision_encoder.hidden_size", "2048" },
    { "vision_encoder.num_channels", "3" }, { "vision_encoder.image_size", "1540" },
    { "vision_encoder.max_image_size", "1540" }, { "vision_encoder.patch_size", "14" },
    { "vision_encoder.rope_theta", "10000" },
    { "vision_encoder.add_pre_mm_projector_layer_norm", "1" },
    { "vision_encoder.adapter_bias", "0" },
    { "vision_encoder.projector_gelu_tanh_approximate", "1" },
    { "vision_config.patch_size", "14" }, { "vision_config.image_size", "1540" },
};

/* params.json's `mtp` block as prep_meta.py flattens it (the release's MTP head). */
const char* const k_mtp[][2] = {
    { "mtp.n_layers", "1" }, { "mtp.depth", "3" }, { "mtp.target_activation_layers", "-1" },
    { "mtp.norm_strategy", "megatron" }, { "mtp.is_moe", "1" }, { "mtp.nope", "nope" },
    { "mtp.shortcut_moe", "1" }, { "mtp.dsa.topk", "2048" }, { "mtp.dsa.n_heads", "4" },
    { "mtp.dsa.head_dim", "128" }, { "mtp.dsa.rope_head_dim", "0" }, { "mtp.dsa.match_nope", "1" },
    { "mtp.dsa.ssmax_scaling", "0" }, { "mtp.dsa.norm_eps", "1e-06" },
    { "mtp.dsa.fp8_indexer", "1" }, { "mtp.dsa.fp8_kv_cache", "0" },
};

RadModelMeta base_meta() {
    RadModelMeta m{};
    m.arch_id = "nemochonk";
    m.name = "test-mistral5-nano-vision";
    m.quant = "";
    m.n_layers = 40;
    m.n_embd = 3072;
    m.n_head = 16;
    m.n_head_kv = 1;
    m.head_dim = 256;
    m.n_ff = 12288;
    m.n_vocab = 262144;
    m.n_ctx_train = 1048576;
    m.n_expert = 512;
    m.n_expert_used = 10;
    m.n_expert_shared = 1;
    m.rms_eps = 1e-5f;
    m.rope_theta = 10000.0f;
    m.rope_scale = 1.0f;
    return m;
}

MetaKV chonk(bool vision) {
    MetaKV kv(base_meta());
    for (const auto& p : k_chonk) kv.set(p[0], p[1]);
    add_blocks(kv);
    if (vision)
        for (const auto& p : k_vision) kv.set(p[0], p[1]);
    return kv;
}

/* The release as converted: MXFP4 routed experts, everything else BF16 as stored. */
void native_encs(RadBuilder& b) {
    const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    b.encs = { { "_exps.", exps }, { "", rad_enc_plain(RAD_BF16) } };
}

int count_ops(const RadBuilder& b, const char* op) {
    int n = 0;
    for (const RecOp& o : b.ops) n += o.op == op;
    return n;
}

/* Every ROWS/COPY/CONCAT piece of one declared weight, in call order. */
struct Piece { std::string src; int64_t first = -1, rows = 0; };
std::vector<Piece> pieces(const RadBuilder& b, const std::string& declared) {
    std::vector<Piece> out;
    for (const RecMap& m : b.maps)
        if (m.declared == declared)
            for (size_t i = 0; i < m.src.size(); ++i)
                out.push_back({ m.src[i], m.mode == RAD_MAP_ROWS ? m.src_index[i] : -1,
                                m.mode == RAD_MAP_ROWS ? m.src_rows[i] : 0 });
    return out;
}

/* ------------------------------------------------------------------ host execution */

struct Kernels {
    KernelPlugin plug;
    explicit Kernels(const char* lib) {
        plug.open_or_throw((home() + "/kernels/" + lib + ".so").c_str(), false);
    }
    const RadKernelInfo* get(const std::string& op) const {
        const RadKernelInfo* k =
            plug.find_if([&op](const RadKernelInfo* r) { return r->op && op == r->op; });
        if (!k) throw std::runtime_error("no host kernel for " + op);
        return k;
    }
};

RadTensor tensor(void* data, uint32_t dtype, const std::vector<int64_t>& shape) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = (uint32_t)shape.size();
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    rad_tensor_pack(&t);
    return t;
}

/* A checkpoint tensor as bf16: its data and shape, or null when absent. */
using Source = std::function<const uint16_t*(const std::string&, std::vector<int64_t>*)>;

/* The declared weight's bf16 values, assembled from its map pieces as rad-convert would: COPY and
 * CONCAT take each source whole (CONCAT along dim 0), ROWS takes its row range. */
std::vector<uint16_t> assemble(const RadBuilder& b, const RecWeight& w, const Source& src) {
    std::vector<uint16_t> out;
    bool any = false;
    for (const RecMap& m : b.maps) {
        if (m.declared != w.name) continue;
        any = true;
        for (size_t i = 0; i < m.src.size(); ++i) {
            std::vector<int64_t> shape;
            const uint16_t* d = src(m.src[i], &shape);
            if (!d) throw std::runtime_error("missing source tensor " + m.src[i]);
            int64_t n = 1;
            for (int64_t s : shape) n *= s;
            if (m.mode == RAD_MAP_ROWS) {
                const int64_t cols = n / shape[0];
                out.insert(out.end(), d + m.src_index[i] * cols,
                           d + (m.src_index[i] + m.src_rows[i]) * cols);
            } else {
                out.insert(out.end(), d, d + n);
            }
        }
    }
    if (!any) throw std::runtime_error("unmapped weight " + w.name);
    int64_t n = 1;
    for (uint32_t i = 0; i < w.d.rank; ++i) n *= w.d.shape[i];
    if ((int64_t)out.size() != n) throw std::runtime_error("weight shape mismatch: " + w.name);
    return out;
}

/* The recorded issues run on host kernels, each with its own views; weights are assembled per
 * issue, so a 30-layer tower never holds more than one layer's linear at a time. Returns every
 * buffer's final values (f32) by name. */
std::map<std::string, std::vector<float>> execute(const Kernels& kernels, const RadBuilder& b,
                                                  const RadCtx& c, const Source& src) {
    std::vector<std::vector<uint64_t>> buffers;
    for (const auto& buf : b.bufs) {
        int64_t n = 1;
        for (uint32_t i = 0; i < buf.d.rank; ++i) n *= buf.d.shape[i];
        buffers.emplace_back((size_t)(rad_dtype_bytes(buf.d.dtype, n) + 7) / 8, 0);
    }
    for (const auto& is : c.issues) {
        const RecOp& op = b.ops.at(is.op - 1);
        std::vector<RadParam> params;
        for (const auto& p : op.p) {
            RadParam v{};
            v.key = p.key.c_str();
            v.kind = p.kind;
            v.ival = p.ival;
            v.ihi = p.ihi;
            v.dval = p.dval;
            v.sval = p.sval.c_str();
            if (v.kind == RAD_P_RANGE) {
                v.kind = RAD_P_INT;
                v.ival = p.ihi;
            }
            params.push_back(v);
        }
        std::vector<std::vector<uint16_t>> held;
        held.reserve(is.opd.size());
        std::vector<RadTensor> ts;
        for (const auto& od : is.opd) {
            if (od.kind == RAD_OPK_RAW) {
                ts.push_back(tensor(od.raw, od.dtype,
                                    od.cols > 0 ? std::vector<int64_t>{ od.rows, od.cols }
                                                : std::vector<int64_t>{ od.rows }));
                continue;
            }
            void* data;
            uint32_t dtype, rank;
            const int64_t* shape;
            if (od.kind == RAD_OPK_BUF) {
                const auto& d = b.bufs.at(od.handle - 1).d;
                data = buffers.at(od.handle - 1).data();
                dtype = d.dtype;
                rank = d.rank;
                shape = d.shape;
            } else {
                const auto& w = b.weights.at(od.handle - 1);
                held.push_back(assemble(b, w, src));
                data = held.back().data();
                dtype = w.d.dtype;
                rank = w.d.rank;
                shape = w.d.shape;
            }
            RadTensor t = tensor(data, dtype, std::vector<int64_t>(shape, shape + rank));
            t.data = (char*)data + rad_dtype_bytes(dtype, od.offset);
            if (od.rows > 0) t.shape[0] = od.rows;
            if (od.cols > 0) t.shape[t.rank - 1] = od.cols;
            ts.push_back(t);
        }
        RadArgs args{};
        args.t = ts.data();
        args.n_t = (int)ts.size();
        args.p = params.data();
        args.n_p = (int)params.size();
        args.world_size = 1;
        const int rc = kernels.get(op.op)->launch(&args, nullptr);
        if (rc != RAD_OK) throw std::runtime_error(op.op + " returned " + std::to_string(rc));
    }
    std::map<std::string, std::vector<float>> result;
    for (size_t i = 0; i < b.bufs.size(); ++i) {
        const auto& d = b.bufs[i].d;
        int64_t count = 1;
        for (uint32_t j = 0; j < d.rank; ++j) count *= d.shape[j];
        auto& values = result[b.bufs[i].name];
        values.resize((size_t)count);
        if (d.dtype == RAD_BF16)
            for (int64_t j = 0; j < count; ++j)
                values[(size_t)j] = rad_bf16_to_f32(((const uint16_t*)buffers[i].data())[j]);
        else if (d.dtype == RAD_F32)
            std::copy_n((const float*)buffers[i].data(), count, values.data());
    }
    return result;
}

/* An encoder batch for one processed picture. */
struct EncPass {
    std::vector<uint16_t> pixels;
    std::vector<int32_t> coord, cu, hh, ww;
    RadBatch batch{};
    explicit EncPass(const rad::mm::Item& it) {
        pixels = it.pixels;
        const int64_t n = it.n_patch;
        coord.resize((size_t)n * 4);
        it.coords(0, n, coord.data());
        cu = { 0, (int32_t)n };
        hh = { it.grid_h };
        ww = { it.grid_w };
        batch.enc = RAD_MM_IMAGE;
        batch.enc_n_patch = n;
        batch.enc_n_seg = 1;
        batch.enc_pixels = pixels.data();
        batch.enc_coord = coord.data();
        batch.enc_cu = cu.data();
        batch.enc_seg_h = hh.data();
        batch.enc_seg_w = ww.data();
        batch.enc_max_seg = (int32_t)n;
    }
};

double rel_l2(const std::vector<float>& got, const std::vector<float>& want, size_t n) {
    double e = 0, w = 0;
    for (size_t i = 0; i < n; ++i) {
        e += ((double)got[i] - want[i]) * ((double)got[i] - want[i]);
        w += (double)want[i] * want[i];
    }
    return std::sqrt(e / w);
}

json fixture() {
    std::ifstream f(std::string(RAD_GOLDEN_FIXTURES) + "/nemochonk_vision.json");
    if (!f) throw std::runtime_error("nemochonk_vision.json fixture missing");
    json j;
    f >> j;
    return j;
}

rad::mm::Processor processor(const RadModelMeta* meta, int64_t max_patches) {
    rad::mm::VisionConfig cfg;
    std::string why;
    if (cfg.from_meta(*meta, &why) != RAD_OK) throw std::runtime_error(why);
    cfg.max_patches = max_patches;
    rad::mm::Processor p;
    if (p.init(cfg, {}, [](const std::string& s) {
            return s == "[IMG]" ? 10 : s == "[IMG_BREAK]" ? 12 : s == "[IMG_END]" ? 13 : -1;
        }) != RAD_OK)
        throw std::runtime_error("processor init failed");
    return p;
}

rad::mm::Frame frame_of(const json& rgb, int w, int h) {
    rad::mm::Frame f;
    f.w = w;
    f.h = h;
    f.rgb.reserve((size_t)w * h * 3);
    for (const auto& v : rgb) f.rgb.push_back((uint8_t)v.get<int>());
    return f;
}

/* The fixture's tiny tower as the container's metadata (its own geometry, the real structure). */
MetaKV tiny_meta(const json& fx) {
    MetaKV kv(base_meta());
    kv.set("model_type", "nemochonk");
    for (const auto& p : k_vision) kv.set(p[0], p[1]);
    const auto& c = fx["config"];
    for (const char* k : { "hidden_size", "num_hidden_layers", "num_attention_heads",
                           "intermediate_size", "image_size", "max_image_size" })
        kv.set((std::string("vision_encoder.") + k).c_str(),
               std::to_string(c[k].get<int64_t>()).c_str());
    return kv;
}

}  // namespace

/* The real geometry: 30 blocks, each one pixtral_rope, the projector once, the scatter into the
 * embedding once; the tower is declared only with an encoder pass and a checkpoint that has one. */
TEST(nemochonk_vision_declares_the_tower_on_the_released_geometry) {
    auto kv = chonk(true);
    {
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = 16384;
        REQUIRE_EQ(nemochonk::declare(&b, kv.meta(), &ctx), RAD_OK);
        CHECK(nemochonk::models[0]->vision.on);
        CHECK_EQ(count_ops(b, "pixtral_rope"), 30);
        CHECK_EQ(count_ops(b, "attn_dense"), 30);   /* the default vision-attention */
        CHECK_EQ(count_ops(b, "embed_attn"), 0);
        CHECK_EQ(count_ops(b, "pixtral_merge"), 1);
        CHECK_EQ(count_ops(b, "gelu_tanh"), 1);
        CHECK_EQ(count_ops(b, "gelu"), 0);
        CHECK_EQ(count_ops(b, "scatter_rows"), 1);
        /* The tower's layer groups follow the 40 blocks', one group left for an MTP layer. */
        {
            int lo = 1 << 30, hi = -1, trunk_hi = -1;
            for (const RecWeight& w : b.weights) {
                if (w.name.rfind("v.blk.", 0) == 0) {
                    lo = std::min(lo, (int)w.d.group.layer);
                    hi = std::max(hi, (int)w.d.group.layer);
                } else if (w.name.rfind("blk.", 0) == 0) {
                    trunk_hi = std::max(trunk_hi, (int)w.d.group.layer);
                }
            }
            CHECK_EQ(trunk_hi, 39);
            CHECK_EQ(lo, 41);
            CHECK_EQ(hi, 70);
        }
        CHECK_EQ(b.encoder_name, std::string("vision"));
        CHECK_EQ(b.encoder.patch_dim, (int64_t)588);
        CHECK_EQ(b.encoder.merge, (int64_t)4);
        CHECK_EQ(b.encoder.max_patches, (int64_t)16384);
        CHECK_EQ(b.encoder.n_embd, (int64_t)3072);
        /* rope_theta and the attention scale as the release states them. */
        for (const RecOp& o : b.ops) {
            if (o.op == "embed_attn" || o.op == "attn_dense")
                for (const auto& p : o.p)
                    if (p.key == "scale") CHECK_NEAR(p.dval, 1 / std::sqrt(128.0), 1e-12);
            if (o.op == "pixtral_rope")
                for (const auto& p : o.p)
                    if (p.key == "theta") CHECK_NEAR(p.dval, 10000.0, 1e-9);
        }
        /* Every tower weight is per-request (so --vision-tower-placement ram can take it) and
         * replicated. */
        int tower = 0;
        bool placement_ok = true;
        for (const RecWeight& w : b.weights)
            if (w.name.rfind("v.", 0) == 0) {
                ++tower;
                placement_ok = placement_ok && w.d.access == RAD_ACCESS_PER_REQUEST &&
                               w.d.shard == RAD_SHARD_NONE && w.d.dtype == RAD_BF16;
            }
        CHECK_EQ(tower, 6 + 30 * 6);
        CHECK(placement_ok);
    }
    /* No tower without the checkpoint's block, or without an encoder pass. */
    for (bool with_pass : { false, true }) {
        auto plain = chonk(!with_pass);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = with_pass ? 16384 : 0;
        REQUIRE_EQ(nemochonk::declare(&b, plain.meta(), &ctx), RAD_OK);
        CHECK(!nemochonk::models[0]->vision.on);
        CHECK_EQ(count_ops(b, "pixtral_rope"), 0);
        CHECK_EQ(count_ops(b, "scatter_rows"), 0);
        CHECK(b.encoder_name.empty());
    }
}

/* Mistral-native names; q's and k's rows permuted within each head from the consolidated
 * interleaved pairs (2i, 2i + 1) onto pixtral_rope's (i, i + 64); v, w1|w3 whole. */
TEST(nemochonk_vision_maps_consolidated_names_and_permutes_qk_rows) {
    auto kv = chonk(true);
    RadBuilder b;
    native_encs(b);
    RadBuildCtx ctx = build_ctx();
    ctx.max_enc_patches = 16384;
    REQUIRE_EQ(nemochonk::declare(&b, kv.meta(), &ctx), RAD_OK);
    auto one = [&](const char* declared) {
        const auto p = pieces(b, declared);
        return p.size() == 1 ? p[0].src : std::string("<") + std::to_string(p.size()) + ">";
    };
    CHECK_EQ(one("v.patch.weight"), std::string("vision_encoder.patch_conv.weight"));
    CHECK_EQ(one("v.pre.weight"), std::string("vision_encoder.ln_pre.weight"));
    CHECK_EQ(one("v.post.weight"), std::string("pre_mm_projector_norm.weight"));
    CHECK_EQ(one("v.merger.weight"), std::string("patch_merger.merging_layer.weight"));
    CHECK_EQ(one("v.linear1.weight"), std::string("vision_language_adapter.w_in.weight"));
    CHECK_EQ(one("v.linear2.weight"), std::string("vision_language_adapter.w_out.weight"));
    CHECK_EQ(one("v.blk.29.out.weight"),
             std::string("vision_encoder.transformer.layers.29.attention.wo.weight"));
    CHECK_EQ(one("v.blk.7.down.weight"),
             std::string("vision_encoder.transformer.layers.7.feed_forward.w2.weight"));
    CHECK_EQ(one("v.blk.0.n1.weight"),
             std::string("vision_encoder.transformer.layers.0.attention_norm.weight"));
    CHECK_EQ(one("v.blk.0.n2.weight"),
             std::string("vision_encoder.transformer.layers.0.ffn_norm.weight"));
    const auto gu = pieces(b, "v.blk.3.gate_up.weight");
    REQUIRE_EQ(gu.size(), (size_t)2);
    CHECK_EQ(gu[0].src, std::string("vision_encoder.transformer.layers.3.feed_forward.w1.weight"));
    CHECK_EQ(gu[1].src, std::string("vision_encoder.transformer.layers.3.feed_forward.w3.weight"));
    const auto qkv = pieces(b, "v.blk.5.qkv.weight");
    REQUIRE_EQ(qkv.size(), (size_t)(2 * 2048 + 1));
    const std::string pre = "vision_encoder.transformer.layers.5.attention.";
    bool ok = true;
    for (int part = 0; part < 2; ++part)
        for (int64_t d = 0; d < 2048; ++d) {
            const Piece& p = qkv[(size_t)(part * 2048 + d)];
            const int64_t h = d / 128, j = d % 128;
            const int64_t want = h * 128 + (j < 64 ? 2 * j : 2 * (j - 64) + 1);
            ok = ok && p.src == pre + (part ? "wk.weight" : "wq.weight") && p.rows == 1 &&
                 p.first == want;
        }
    CHECK(ok);
    CHECK_EQ(qkv.back().src, pre + "wv.weight");
    CHECK_EQ(qkv.back().first, (int64_t)0);
    CHECK_EQ(qkv.back().rows, (int64_t)2048);
    /* The permutation is a bijection on every head. */
    std::set<int64_t> seen;
    for (int64_t d = 0; d < 2048; ++d) seen.insert(nemochonk::PixtralNative::rope_dst(d, 128));
    CHECK_EQ(seen.size(), (size_t)2048);
}

/* An encoder pass issues the tower; a text pass with image rows scatters them into the embedding
 * after the lookup and before the reduce, at one and two ranks. */
TEST(nemochonk_vision_steps_encoder_and_scatter_passes) {
    auto kv = chonk(true);
    for (int world : { 1, 2 }) {
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx(0, world);
        ctx.max_enc_patches = 64;
        REQUIRE_EQ(nemochonk::declare(&b, kv.meta(), &ctx), RAD_OK);
        /* Encoder: one 4 x 6 grid. */
        std::vector<uint16_t> px(24 * 588, 0);
        std::vector<int32_t> coord(24 * 4), cu{ 0, 24 }, hh{ 4 }, ww{ 6 };
        for (int p = 0; p < 24; ++p) {
            coord[p] = p / 6;
            coord[24 + p] = p % 6;
            coord[48 + p] = 4;
            coord[72 + p] = 6;
        }
        RadBatch eb{};
        eb.enc = RAD_MM_IMAGE;
        eb.enc_n_patch = 24;
        eb.enc_n_seg = 1;
        eb.enc_pixels = px.data();
        eb.enc_coord = coord.data();
        eb.enc_cu = cu.data();
        eb.enc_seg_h = hh.data();
        eb.enc_seg_w = ww.data();
        eb.enc_max_seg = 24;
        RadCtx ec{ .b = &b, .batch = &eb };
        nemochonk::step(&ec, &eb);
        CHECK(ec.step_fail.empty());
        const auto iss = issued_ops(b, ec);
        CHECK_EQ(count_issued(iss, "pixtral_rope"), 30);
        CHECK_EQ(count_issued(iss, "gelu_tanh"), 1);
        CHECK_EQ(count_issued(iss, "embed_lookup"), 0);
        /* An odd grid is refused before anything is issued. */
        hh[0] = 3;
        eb.enc_n_patch = 18;
        cu[1] = 18;
        RadCtx bad{ .b = &b, .batch = &eb };
        nemochonk::step(&bad, &eb);
        CHECK(!bad.step_fail.empty());
        CHECK(bad.issues.empty());
        /* Text with six image rows. */
        auto trunk = kit(b, {}, { 12 });
        std::vector<uint16_t> rows(6 * 3072, 0);
        std::vector<int32_t> at{ 1, 2, 3, 5, 6, 7 };
        trunk->b.n_mm_rows = 6;
        trunk->b.mm_rows = at.data();
        trunk->b.mm_embd = rows.data();
        auto v = run_passes(b, nemochonk::step, { trunk.get() }, 0, world);
        CHECK_PASSES(b, v);
        const auto ti = issued_ops(b, *v[0]);
        CHECK_EQ(count_issued(ti, "scatter_rows"), 1);
        int lookup = -1, scatter = -1, reduce = -1;
        for (size_t i = 0; i < ti.size(); ++i) {
            if (ti[i] == "embed_lookup" && lookup < 0) lookup = (int)i;
            if (ti[i] == "scatter_rows") scatter = (int)i;
            if ((ti[i] == "all_reduce" || ti[i].rfind("all_reduce", 0) == 0) && reduce < 0)
                reduce = (int)i;
        }
        CHECK(lookup >= 0 && scatter == lookup + 1);
        if (world > 1) CHECK(reduce == scatter + 1);
        /* The same text with no rows issues no scatter. */
        auto plain_pass = kit(b, {}, { 12 });
        auto v2 = run_passes(b, nemochonk::step, { plain_pass.get() }, 0, world);
        CHECK_PASSES(b, v2);
        CHECK_EQ(count_issued(issued_ops(b, *v2[0]), "scatter_rows"), 0);
    }
    /* Image rows or an encoder pass with no tower declared are refused. */
    {
        auto plain = chonk(false);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(nemochonk::declare(&b, plain.meta(), &ctx), RAD_OK);
        auto trunk = kit(b, {}, { 4 });
        std::vector<uint16_t> rows(3072, 0);
        std::vector<int32_t> at{ 1 };
        trunk->b.n_mm_rows = 1;
        trunk->b.mm_rows = at.data();
        trunk->b.mm_embd = rows.data();
        auto v = run_passes(b, nemochonk::step, { trunk.get() });
        CHECK(!v[0]->step_fail.empty());
        RadBatch eb{};
        eb.enc = RAD_MM_IMAGE;
        RadCtx ec{ .b = &b, .batch = &eb };
        nemochonk::step(&ec, &eb);
        CHECK(!ec.step_fail.empty());
    }
}

/* The MTP head's draft passes take the same image rows as the trunk (rad_block_nemochonk_mtp.h,
 * "Images"): a second scatter, declared on the head's own embedding, issued right after the head's
 * lookup and before the lookup's reduce on a history pass that carries rows (the batch builder has
 * shifted them one back with the tokens), with the pass's own row data; none on a draft round or a
 * history pass without rows. The lint holds every buffer the trunk, history and round passes touch
 * to its planned range. With no tower declared a draft pass with rows is refused rather than run
 * (the core stages media only for a program that declared an encoder). */
TEST(nemochonk_vision_mtp_draft_passes_scatter_image_rows) {
    auto with_mtp = [](bool vision) {
        auto kv = chonk(vision);
        for (const auto& p : k_mtp) kv.set(p[0], p[1]);
        return kv;
    };
    for (int world : { 1, 2 }) {
        auto kv = with_mtp(true);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = spec_ctx(0, world, 2);
        ctx.max_enc_patches = 64;
        REQUIRE_EQ(nemochonk::declare(&b, kv.meta(), &ctx), RAD_OK);
        const auto& m = *nemochonk::models[0];
        REQUIRE(m.have_mtp);
        REQUIRE(m.vision.on);
        CHECK_EQ(count_ops(b, "scatter_rows"), 2);
        CHECK(m.mtp.images.op != 0 && m.mtp.images.op != m.inject.op);
        CHECK_EQ(m.mtp.images.dst, m.mtp.embedding);
        /* A 12-token prefill chunk with six image rows, its history pass (rows shifted one back),
         * and draft round 2. */
        auto trunk = kit(b, {}, { 12 });
        std::vector<uint16_t> rows(6 * 3072, 0);
        std::vector<int32_t> at{ 1, 2, 3, 5, 6, 7 }, shifted{ 0, 1, 2, 4, 5, 6 };
        trunk->b.n_mm_rows = 6;
        trunk->b.mm_rows = at.data();
        trunk->b.mm_embd = rows.data();
        auto his = history_pass(b, *trunk);
        his->b.n_mm_rows = 6;
        his->b.mm_rows = shifted.data();
        his->b.mm_embd = rows.data();
        auto r2 = round_pass(b, 1, 2);
        auto v = run_passes(b, nemochonk::step, { trunk.get(), his.get(), r2.get() }, 0, world);
        CHECK_PASSES(b, v);
        const auto hi = issued_ops(b, *v[1]);
        CHECK_EQ(count_issued(hi, "scatter_rows"), 1);
        int lookup = -1, scatter = -1, reduce = -1;
        for (size_t i = 0; i < hi.size(); ++i) {
            if (hi[i] == "embed_lookup" && lookup < 0) lookup = (int)i;
            if (hi[i] == "scatter_rows") scatter = (int)i;
            if (hi[i].rfind("all_reduce", 0) == 0 && reduce < 0) reduce = (int)i;
        }
        CHECK(lookup >= 0 && scatter == lookup + 1);
        if (world > 1) CHECK(reduce == scatter + 1);
        /* The head's op over the head's embedding, with this pass's rows and data. */
        const RecIssue* sc = issue_of(b, *v[1], "scatter_rows");
        REQUIRE(sc != nullptr);
        CHECK_EQ(sc->op, m.mtp.images.op);
        CHECK_EQ(sc->n, (int64_t)6);
        REQUIRE_EQ(sc->opd.size(), (size_t)3);
        CHECK(sc->opd[0].kind == RAD_OPK_RAW && sc->opd[0].raw == (const void*)rows.data());
        CHECK(sc->opd[1].kind == RAD_OPK_RAW && sc->opd[1].raw == (const void*)shifted.data());
        CHECK(sc->opd[2].kind == RAD_OPK_BUF && sc->opd[2].handle == m.mtp.embedding);
        CHECK_EQ(sc->opd[2].rows, his->b.n_tok);
        CHECK_EQ(count_issued(issued_ops(b, *v[2]), "scatter_rows"), 0);
        /* The same history pass without rows issues no scatter. */
        auto plain_his = history_pass(b, *trunk);
        auto v2 = run_passes(b, nemochonk::step, { trunk.get(), plain_his.get() }, 0, world);
        CHECK_PASSES(b, v2);
        CHECK_EQ(count_issued(issued_ops(b, *v2[1]), "scatter_rows"), 0);
    }
    /* No tower: the head declares no scatter; a history pass with rows is refused, one without
     * runs. */
    {
        auto kv = with_mtp(false);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = spec_ctx(0, 1, 2);
        REQUIRE_EQ(nemochonk::declare(&b, kv.meta(), &ctx), RAD_OK);
        REQUIRE(nemochonk::models[0]->have_mtp);
        CHECK_EQ(count_ops(b, "scatter_rows"), 0);
        auto trunk = kit(b, {}, { 4 });
        auto his = history_pass(b, *trunk);
        std::vector<uint16_t> rows(3072, 0);
        std::vector<int32_t> at{ 1 };
        his->b.n_mm_rows = 1;
        his->b.mm_rows = at.data();
        his->b.mm_embd = rows.data();
        auto v = run_passes(b, nemochonk::step, { his.get() });
        CHECK(!v[0]->step_fail.empty());
        CHECK(v[0]->issues.empty());
        his->b.n_mm_rows = 0;
        his->b.mm_rows = nullptr;
        his->b.mm_embd = nullptr;
        auto v2 = run_passes(b, nemochonk::step, { trunk.get(), his.get() });
        CHECK_PASSES(b, v2);
    }
}

/* The trunk's final read, norm, gather and head are declared after every block, where step()
 * issues them, so `streams` stays planned live across the last block's mixer and FFN (each block
 * declares its wide-residual reads and writes before its mixer and FFN). The four-block cut the
 * host-backend validation container is made of (GDP/dense, GDP/dense, GDP, DSA/MoE) ends in a MoE
 * block whose expert scratch is first declared after that block's connections: with the final ops
 * declared before the loop, the lint flagged the MoE writing transients planned disjoint from
 * `streams` between the block's two `streams` writes, and on the host the MTP head's packing put
 * moe_eff_x on `streams` (a different first token whenever a prompt's last chunk ran 38 rows or
 * more). With and without the head, one and two ranks: a 64-row prefill, then the head's history
 * pass and a round. */
TEST(nemochonk_cut_trunk_keeps_streams_live_through_its_last_block) {
    for (bool mtp : { false, true })
        for (int world : { 1, 2 }) {
            RadModelMeta bm = base_meta();
            bm.n_layers = 4;
            MetaKV kv(bm);
            for (const auto& p : k_chonk) kv.set(p[0], p[1]);
            kv.set("nemochonk.mixer_layers", "0 2 4 5");
            kv.set("nemochonk.mixer_types", "gdp gdp gdp dsa");
            kv.set("nemochonk.ffn_types", "dense dense none moe");
            kv.set("nemochonk.ffn_layers", "1 3 -1 5");
            if (mtp)
                for (const auto& p : k_mtp) kv.set(p[0], p[1]);
            RadBuilder b;
            native_encs(b);
            RadBuildCtx ctx = mtp ? spec_ctx(0, world, 2) : build_ctx(0, world);
            REQUIRE_EQ(nemochonk::declare(&b, kv.meta(), &ctx), RAD_OK);
            CHECK_EQ(nemochonk::models[0]->have_mtp, mtp);
            auto trunk = kit(b, {}, { 64 });
            std::unique_ptr<Kit> his, r2;
            std::vector<const Kit*> passes{ trunk.get() };
            if (mtp) {
                his = history_pass(b, *trunk);
                r2 = round_pass(b, 1, 2);
                passes.push_back(his.get());
                passes.push_back(r2.get());
            }
            auto v = run_passes(b, nemochonk::step, passes, 0, world);
            CHECK_PASSES(b, v);
        }
}

TEST(nemochonk_vision_probe_and_refusals) {
    auto kv = chonk(true);
    RadArchProbe pb{};
    REQUIRE_EQ(nemochonk::probe(kv.meta(), &pb), RAD_OK);
    CHECK_EQ(pb.enc_merge, 4);
    CHECK_EQ(pb.shape_probe_ok, 1);
    CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
    auto none = chonk(false);
    RadArchProbe pn{};
    REQUIRE_EQ(nemochonk::probe(none.meta(), &pn), RAD_OK);
    CHECK_EQ(pn.enc_merge, 0);
    const char* const bad[][2] = {
        { "vision_encoder.mm_projector_id", "mlp" },
        { "vision_encoder.adapter_bias", "1" },
        { "vision_encoder.add_pre_mm_projector_layer_norm", "0" },
        { "vision_encoder.spatial_merge_size", "1" },
        { "vision_encoder.num_attention_heads", "15" },
        { "vision_encoder.num_channels", "4" },
    };
    for (const auto& kvp : bad) {
        auto m = chonk(true);
        m.set(kvp[0], kvp[1]);
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = 16384;
        int rc = 0;
        stderr_of([&] { rc = nemochonk::declare(&b, m.meta(), &ctx); });
        CHECK(rc < 0);
    }
    /* The vision-attention option picks the tower's attention op; anything else is refused. */
    for (const char* val : { "attn_dense", "embed_attn", "flash" }) {
        RadModelMeta mm = *kv.meta();
        const RadParam opt = RAD_STR("vision-attention", val);
        mm.options = &opt;
        mm.n_options = 1;
        RadBuilder b;
        native_encs(b);
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = 16384;
        int rc = 0;
        stderr_of([&] { rc = nemochonk::declare(&b, &mm, &ctx); });
        if (!std::strcmp(val, "flash")) {
            CHECK(rc < 0);
            continue;
        }
        REQUIRE_EQ(rc, RAD_OK);
        const bool dense = !std::strcmp(val, "attn_dense");
        CHECK_EQ(count_ops(b, "attn_dense"), dense ? 30 : 0);
        CHECK_EQ(count_ops(b, "embed_attn"), dense ? 0 : 30);
    }
    /* A recipe that re-encodes the tower is refused. */
    {
        RadBuilder b;
        RadEncoding i8 = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
        const RadEncoding exps = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
        b.encs = { { "_exps.", exps }, { "v.blk.3.qkv", i8 }, { "", rad_enc_plain(RAD_BF16) } };
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = 16384;
        int rc = 0;
        stderr_of([&] { rc = nemochonk::declare(&b, kv.meta(), &ctx); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }
}

/* mistral_common's processor: the nemochonk container's block selects it, the size rule rounds
 * half to even and ceils to whole merged patches, and a row of [IMG] ends in [IMG_BREAK] (the
 * last [IMG_END]). A text-only nemochonk container selects no processor. */
TEST(nemochonk_vision_processor_follows_mistral_common) {
    const json fx = fixture();
    auto kv = chonk(true);
    rad::mm::VisionConfig cfg;
    std::string why;
    REQUIRE_EQ(cfg.from_meta(*kv.meta(), &why), RAD_OK);
    CHECK(cfg.family == rad::mm::Family::Pixtral);
    CHECK(cfg.pixtral_mistral_common);
    CHECK_EQ(cfg.pixtral_longest_edge, 1540);
    CHECK_EQ(cfg.tok_image, 10);
    CHECK_EQ(cfg.patch, 14);
    CHECK_EQ(cfg.merge, 2);
    CHECK_NEAR(cfg.mean[0], 0.48145466f, 1e-7);
    CHECK_NEAR(cfg.stdv[2], 0.27577711f, 1e-7);
    {
        auto plain = chonk(false);
        rad::mm::VisionConfig c2;
        std::string w2;
        CHECK(c2.from_meta(*plain.meta(), &w2) != RAD_OK || !c2.pixtral_mistral_common);
    }
    const auto proc = processor(kv.meta(), 16384);
    for (const auto& tc : fx["token_cases"]) {
        const int w = tc[0], h = tc[1], wt = tc[2], ht = tc[3];
        rad::mm::Frame f;
        f.w = w;
        f.h = h;
        f.rgb.assign((size_t)w * h * 3, 128);
        std::shared_ptr<rad::mm::Item> it;
        REQUIRE_EQ(proc.image_from(f, &it, &why), RAD_OK);
        CHECK_EQ(it->grid_w, 2 * wt);
        CHECK_EQ(it->grid_h, 2 * ht);
        CHECK_EQ(it->expand.size(), (size_t)((wt + 1) * ht));
        CHECK_EQ(it->row_tokens.size(), (size_t)(wt * ht));
        CHECK_EQ(it->expand.back(), 13);
        CHECK_EQ(it->expand[(size_t)wt], ht > 1 ? 12 : 13);
        CHECK_EQ(it->expand[0], 10);
    }
    /* The tiny extreme-aspect case reported scrambled: 33 x 17 is one row of two merged tokens
     * over a 2 x 4 patch grid, raster order, its patches the resized picture's. */
    {
        rad::mm::Frame f;
        f.w = 33;
        f.h = 17;
        f.rgb.resize((size_t)33 * 17 * 3);
        for (size_t i = 0; i < f.rgb.size(); ++i) f.rgb[i] = (uint8_t)(i * 37 % 251);
        std::shared_ptr<rad::mm::Item> it;
        REQUIRE_EQ(proc.image_from(f, &it, &why), RAD_OK);
        CHECK_EQ(it->grid_h, 2);
        CHECK_EQ(it->grid_w, 4);
        CHECK_EQ(it->n_patch, (int64_t)8);
        CHECK(it->expand == std::vector<int32_t>({ 10, 10, 13 }));
        std::vector<int32_t> crd(8 * 4);
        it->coords(0, 8, crd.data());
        bool raster = true;
        for (int p = 0; p < 8; ++p)
            raster = raster && crd[p] == p / 4 && crd[8 + p] == p % 4 && crd[16 + p] == 2 &&
                     crd[24 + p] == 4;
        CHECK(raster);
        std::vector<float> px;
        rad::mm::resize_area_cv(f, 56, 28, &px);
        /* Patch (row 1, col 3), channel 2, pixel (5, 9): its value from the resized picture. */
        const int py = 1, pxi = 3, ch = 2, y = 5, x = 9;
        const float v = px[((size_t)(py * 14 + y) * 56 + pxi * 14 + x) * 3 + ch];
        const uint16_t want = rad_f32_to_bf16((v / 255.0f - cfg.mean[ch]) / cfg.stdv[ch]);
        CHECK_EQ(it->pixels[(size_t)(py * 4 + pxi) * it->patch_dim + (size_t)ch * 196 + y * 14 + x],
                 want);
    }
}

/* OpenCV INTER_AREA's three paths (whole-number shrink, fractional shrink, the linear emulation
 * when a side grows) and the unchanged size, against the reference's matrices. */
TEST(nemochonk_vision_resize_matches_opencv_inter_area) {
    const json fx = fixture();
    for (const auto& rc : fx["resize_cases"]) {
        const int sw = rc["src_wh"][0], sh = rc["src_wh"][1], dw = rc["dst_wh"][0],
                  dh = rc["dst_wh"][1];
        const auto f = frame_of(rc["src"], sw, sh);
        std::vector<float> got;
        rad::mm::resize_area_cv(f, dw, dh, &got);
        REQUIRE_EQ(got.size(), rc["dst"].size());
        double worst = 0;
        for (size_t i = 0; i < got.size(); ++i)
            worst = std::max(worst, std::fabs((double)got[i] - rc["dst"][i].get<double>()));
        if (worst > 2e-3)
            std::fprintf(stderr, "    %dx%d -> %dx%d: max |diff| %.6g\n", sw, sh, dw, dh, worst);
        CHECK(worst <= 2e-3);
    }
}

/* The tiny tower end to end on libref: the processor's patches equal the reference's, and the
 * tower and the projected embeddings match the fp32 reference (which applies the rotary in
 * Mistral's interleaved form on the unpermuted weights). */
TEST(nemochonk_vision_tiny_tower_matches_the_torch_reference) {
    const json fx = fixture();
    auto kv = tiny_meta(fx);
    const int64_t embd = fx["embd"];
    const auto proc = processor(kv.meta(), 64);
    const int w = fx["image_wh"][0], h = fx["image_wh"][1];
    std::shared_ptr<rad::mm::Item> it;
    std::string why;
    REQUIRE_EQ(proc.image_from(frame_of(fx["image_rgb"], w, h), &it, &why), RAD_OK);
    CHECK_EQ(it->grid_h, fx["grid"][0].get<int>());
    CHECK_EQ(it->grid_w, fx["grid"][1].get<int>());
    CHECK(it->expand == fx["tokens"].get<std::vector<int32_t>>());
    const auto want_px = fx["pixels_bf16"].get<std::vector<uint16_t>>();
    REQUIRE_EQ(it->pixels.size(), want_px.size());
    size_t px_diff = 0;
    for (size_t i = 0; i < want_px.size(); ++i) px_diff += it->pixels[i] != want_px[i];
    CHECK_EQ(px_diff, (size_t)0);

    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_enc_patches = 64;
    nemochonk::PixtralNative v;
    rad::arch::Names nm("");
    REQUIRE_EQ(v.declare(&b, kv.meta(), &ctx, nm, embd, 0), RAD_OK);
    EncPass pass(*it);
    RadCtx c{ .b = &b, .batch = &pass.batch };
    v.step(&c, &pass.batch);
    REQUIRE(c.step_fail.empty());
    CHECK_LINT(b, &c);
    std::map<std::string, std::vector<uint16_t>> W;
    std::map<std::string, std::vector<int64_t>> S;
    for (const auto& e : fx["weights"].items()) {
        W[e.key()] = e.value()["bf16"].get<std::vector<uint16_t>>();
        S[e.key()] = e.value()["shape"].get<std::vector<int64_t>>();
    }
    const Source src = [&](const std::string& n, std::vector<int64_t>* shape) -> const uint16_t* {
        auto i = W.find(n);
        if (i == W.end()) return nullptr;
        *shape = S[n];
        return i->second.data();
    };
    Kernels kernels("libref");
    const auto got = execute(kernels, b, c, src);
    const auto tower = fx["tower"].get<std::vector<float>>();
    const auto embeds = fx["embeds"].get<std::vector<float>>();
    const double rt = rel_l2(got.at("v.x"), tower, tower.size());
    const double re = rel_l2(got.at("v.out"), embeds, embeds.size());
    const auto tower16 = fx["tower_bf16"].get<std::vector<float>>();
    const auto embeds16 = fx["embeds_bf16"].get<std::vector<float>>();
    const double rt16 = rel_l2(got.at("v.x"), tower16, tower16.size());
    const double re16 = rel_l2(got.at("v.out"), embeds16, embeds16.size());
    std::fprintf(stderr, "    tiny tower vs torch fp32: tower %.3g, embeds %.3g; vs torch bf16: "
                         "tower %.3g, embeds %.3g (rel L2)\n", rt, re, rt16, re16);
    CHECK(rt < 0.04);
    CHECK(re < 0.04);
    CHECK(rt16 < 0.03);
    CHECK(re16 < 0.03);
    /* Unpermuted q/k rows (the HF rotate-half pairing on consolidated weights) must not match:
     * the check above is sensitive to the pairing. */
    RadBuilder b2;
    nemochonk::PixtralNative v2;
    rad::arch::Names nm2("");
    REQUIRE_EQ(v2.declare(&b2, kv.meta(), &ctx, nm2, embd, 0), RAD_OK);
    {
        std::map<std::string, int> next;
        for (RecMap& m : b2.maps)
            if (m.mode == RAD_MAP_ROWS)
                for (size_t i = 0; i < m.src.size(); ++i)
                    if (m.src_rows[i] == 1) m.src_index[i] = next[m.declared + "|" + m.src[i]]++;
    }
    RadCtx c2{ .b = &b2, .batch = &pass.batch };
    v2.step(&c2, &pass.batch);
    const auto wrong = execute(kernels, b2, c2, src);
    const double rw2 = rel_l2(wrong.at("v.out"), embeds, embeds.size());
    std::fprintf(stderr, "    same tower with unpermuted q/k rows: embeds rel L2 %.3g\n", rw2);
    CHECK(rw2 > 5 * re);
}

/* The released tower on one picture through host kernels, dumped for an outside reference
 * (opt-in; see the header). It reads the whole tower (~3.2 GB) from the release. */
TEST(nemochonk_vision_released_tower_dump) {
    const char* on = std::getenv("RAD_TEST_NEMOCHONK_VISION");
    if (!on || std::strcmp(on, "1")) SKIP("set RAD_TEST_NEMOCHONK_VISION=1 to run the released tower");
    const char* sd = std::getenv("RAD_TEST_NEMOCHONK_SRC");
    const char* im = std::getenv("RAD_TEST_NEMOCHONK_IMAGE");
    const char* wh = std::getenv("RAD_TEST_NEMOCHONK_WH");
    const char* dd = std::getenv("RAD_TEST_NEMOCHONK_DUMP");
    const char* kl = std::getenv("RAD_TEST_NEMOCHONK_KERNELS");
    REQUIRE(sd && im && wh && dd);
    const std::string srcdir = sd;
    NEED_ARTIFACT(srcdir + "/consolidated.safetensors.index.json");
    int w = 0, h = 0;
    REQUIRE_EQ(std::sscanf(wh, "%d,%d", &w, &h), 2);
    json index;
    {
        std::ifstream f(srcdir + "/consolidated.safetensors.index.json");
        f >> index;
    }
    std::map<std::string, std::unique_ptr<rad::SafeTensorsFile>> shards;
    const Source src = [&](const std::string& n, std::vector<int64_t>* shape) -> const uint16_t* {
        const auto& wm = index["weight_map"];
        if (!wm.contains(n)) return nullptr;
        const std::string shard = wm[n].get<std::string>();
        auto& f = shards[shard];
        if (!f) {
            f = std::make_unique<rad::SafeTensorsFile>();
            if (f->open(srcdir + "/" + shard) != RAD_OK) throw std::runtime_error("open " + shard);
        }
        const rad::StTensor* t = f->find(n);
        if (!t || t->dtype != RAD_BF16) return nullptr;
        *shape = t->shape;
        return (const uint16_t*)t->data;
    };
    rad::mm::Frame f;
    f.w = w;
    f.h = h;
    {
        std::ifstream in(im, std::ios::binary);
        f.rgb.assign((size_t)w * h * 3, 0);
        in.read((char*)f.rgb.data(), (std::streamsize)f.rgb.size());
        REQUIRE((size_t)in.gcount() == f.rgb.size());
    }
    auto kv = chonk(true);
    /* RAD_TEST_NEMOCHONK_LAYERS=L runs the first L blocks only (then the projector), to see where
     * a difference from the reference starts. */
    if (const char* nl = std::getenv("RAD_TEST_NEMOCHONK_LAYERS"); nl && *nl)
        kv.set("vision_encoder.num_hidden_layers", nl);
    const auto proc = processor(kv.meta(), 16384);
    std::shared_ptr<rad::mm::Item> it;
    std::string why;
    REQUIRE_EQ(proc.image_from(f, &it, &why), RAD_OK);
    /* RAD_TEST_NEMOCHONK_ATTN: the plugin option vision-attention (embed_attn or attn_dense). */
    const char* ao = std::getenv("RAD_TEST_NEMOCHONK_ATTN");
    RadModelMeta mm = *kv.meta();
    const RadParam opt = RAD_STR("vision-attention", ao && *ao ? ao : "attn_dense");
    mm.options = &opt;
    mm.n_options = 1;
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_enc_patches = it->n_patch;
    nemochonk::PixtralNative v;
    rad::arch::Names nm("");
    REQUIRE_EQ(v.declare(&b, &mm, &ctx, nm, 3072, 41), RAD_OK);
    EncPass pass(*it);
    RadCtx c{ .b = &b, .batch = &pass.batch };
    v.step(&c, &pass.batch);
    REQUIRE(c.step_fail.empty());
    Kernels kernels(kl && *kl ? kl : "libref");
    const auto t0 = std::chrono::steady_clock::now();
    const auto got = execute(kernels, b, c, src);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::string dir = dd;
    auto dump = [&](const std::string& name, const void* p, size_t bytes) {
        std::ofstream o(dir + "/" + name, std::ios::binary);
        o.write((const char*)p, (std::streamsize)bytes);
    };
    const int64_t n = it->n_patch, r = n / 4;
    dump("pixels_bf16.bin", it->pixels.data(), it->pixels.size() * 2);
    dump("tower_f32.bin", got.at("v.x").data(), (size_t)n * 2048 * 4);
    dump("post_f32.bin", got.at("v.h").data(), (size_t)n * 2048 * 4);
    dump("embeds_f32.bin", got.at("v.out").data(), (size_t)r * 3072 * 4);
    json meta;
    meta["image_wh"] = { w, h };
    meta["grid"] = { it->grid_h, it->grid_w };
    meta["patch_dim"] = it->patch_dim;
    meta["tokens"] = it->expand;
    meta["kernels"] = kl && *kl ? kl : "libref";
    meta["seconds"] = secs;
    meta["layers"] = v.depth;
    meta["attention"] = v.attn_op;
    std::ofstream(dir + "/meta.json") << meta.dump(1);
    std::fprintf(stderr, "    released tower: %dx%d -> grid %dx%d, %lld patches, %lld rows, %.1f s "
                         "on %s\n", w, h, it->grid_h, it->grid_w, (long long)n, (long long)r, secs,
                 kl && *kl ? kl : "libref");
}

RAD_TEST_MAIN()
