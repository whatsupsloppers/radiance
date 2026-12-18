/* nemochonk -- Mistral NemoChonk "Mistral Large 5 / Mistral 5 Nano" 95B-A7B text trunk.
 *
 * Architecture: 40 fused decoder blocks over three BF16 wide-residual streams.
 *   mixer: Gated DeltaProduct (GDP, 24 heads K=128 V=64 U=3), or DSA sparse MQA
 *          (16 Q heads, 1 KV head, 256-wide NoPE, FP8 lightning indexer topk 2048).
 *   FFN:   dense clamped-ReLU^2, or a latent shortcut MoE (512 experts, top-10,
 *          768-wide latent, MXFP4 routed experts, clamped-ReLU^2 at 16, shared expert).
 * Every block reads its input from the streams through a learned sigmoid gate and wears
 * its update back with a learned write/retention gate (WideResidualConnection).
 *
 * FP8/FP8-KV trunks are intentionally not declared. The MTP draft head is declared when the
 * deployment drafts with it (rad_block_nemochonk_mtp.h), and any speculative serve verifies the
 * GDP blocks in gdp_recurrent_update's anchor form (rad_gdp_anchor.h). The Pixtral vision tower
 * (rad_block_vision.h) is declared when the checkpoint carries params.json's `vision_encoder`
 * block and the deployment gives the encoder a pass; its rows replace the [IMG] placeholders'
 * embeddings before the embedding's all-reduce, and the MTP head scatters the same rows (shifted
 * with its tokens on a history pass) into its own embedding.
 * Trunk BF16 weights and MXFP4 experts stay in the checkpoint's own representation. */
#include <arch/rad_arch.h>
#include <arch/rad_block_moe_q.h>
#include <arch/rad_linear.h>
#include "rad_block_nemochonk_mtp.h"
#include "rad_gdp_anchor.h"
#include "rad_block_vision.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace nemochonk {
using namespace rad::arch;

static constexpr int64_t kEmbd = 3072;
static constexpr int64_t kDenseFF = 12288;
static constexpr int64_t kMoeFF = 4096;
static constexpr int64_t kMoeLatent = 768;
static constexpr int64_t kMoeTopK = 10;
static constexpr int64_t kMoeExperts = 512;
static constexpr int64_t kStreams = 3;
static constexpr int64_t kAttnHeads = 16;
static constexpr int64_t kAttnKV = 1;
static constexpr int64_t kAttnHeadDim = 256;
static constexpr int64_t kGdpHeads = 24;
static constexpr int64_t kGdpHeadK = 128;
static constexpr int64_t kGdpHeadV = 64;
static constexpr int64_t kGdpU = 3;
static constexpr int64_t kGdpConv = 4;
static constexpr int64_t kIdxHeads = 4;
/* The width the container's `nemochonk.index_heads_padded` records (the release's 4 indexer heads
 * padded to the 16 the old dsa_token_score rows required). Checked as part of the geometry; the
 * plugin now scores the 4 real heads (dsa_token_score at heads 4) and pads nothing. */
static constexpr int64_t kIdxHeadsPadMeta = 16;
static constexpr int64_t kIdxDim = 128;
static constexpr int64_t kIdxBlock = 16;
static constexpr int64_t kTopk = 2048;
static constexpr int64_t kKVBlock = 16;
static constexpr int64_t kConvDimGdp = kGdpHeads * kGdpHeadK + kGdpHeads * kGdpU * kGdpHeadK +
                                         kGdpHeads * kGdpU * kGdpHeadV;
static constexpr int64_t kInDimGdp = kConvDimGdp + kGdpHeads * kGdpHeadV;
static constexpr int64_t kScoreMaxBytes = 128LL << 20;

struct Lin {
    rad_weight w = 0;
    rad_op op = 0;
    int64_t N = 0, K = 0;
    const char* dtype = "bf16";

    void issue(RadCtx* c, int64_t rows, RadOperand x, RadOperand y) const {
        RAD_ISSUE_N(c, op, rows, x, RAD_W(w), y);
    }
};

struct Block {
    int mixer_layer = 0, ffn_layer = -1;
    int mixer = 0;   /* 0 gdp, 1 dsa */
    int ffn = 0;     /* 0 none, 1 dense, 2 moe */

    /* Wide residual connections at this block (attention, and FFN when present). */
    rad_weight a_read = 0, a_write = 0, a_ret = 0, a_norm = 0;
    rad_weight f_read = 0, f_write = 0, f_ret = 0, f_norm = 0;
    rad_op op_a_read = 0, op_a_norm = 0, op_a_write = 0;
    rad_op op_f_read = 0, op_f_norm = 0, op_f_write = 0;
    /* MoE shortcut read. */
    rad_weight s_read = 0, s_norm = 0;
    rad_op op_s_read = 0, op_s_norm = 0;

    /* GDP mixer. */
    LinearQ lq_in{};
    rad_weight w_ab = 0, w_conv = 0, w_alog = 0, w_dtb = 0, w_onorm = 0, w_wo = 0;
    rad_op op_ab = 0, op_conv = 0, op_prep = 0, op_kkt = 0, op_scan = 0;
    rad_op op_gnorm_pre = 0, op_gnorm_dec = 0, op_recur = 0, op_wo = 0;

    /* DSA mixer. */
    LinearQ lq_q{}, lq_k{}, lq_v{}, lq_o{};
    rad_weight idx_qn_w = 0, idx_qn_b = 0, idx_wqb = 0, idx_wk = 0, idx_kn_w = 0, idx_kn_b = 0,
               idx_wproj = 0;
    rad_op op_qn = 0, op_wqb = 0, op_wk_g = 0, op_kn = 0;
    rad_op op_idx_gate = 0, op_gate_cast = 0;

    /* Dense / shared FFN. */
    LinearQ lq_dw1{}, lq_dw2{}, lq_sw1{}, lq_sw2{};
    rad_op op_dw_act = 0, op_sw_act = 0;
    /* MoE routed adapters and join. */
    LinearQ lq_moe_down{}, lq_moe_up{};
    rad_weight routed_norm_w = 0;
    rad_op op_routed_norm = 0, op_join = 0;
    MoeQ moe;
};

struct Model {
    Names nm{""};
    Geom g{};
    int64_t T = 0, E = kEmbd;
    int64_t n_blocks = 0;
    int64_t local_heads_gdp = 0;  /* GDP qk/v heads per rank */
    int64_t local_heads_dsa = 0;  /* DSA Q heads per rank */
    int64_t moe_rows = 0;
    int64_t score_cols = 0, score_rows = 0;
    std::vector<int> mix_layer, ffn_layer, mixer, ffn;

    rad_kvgroup kv_attn = 0, kv_index = 0, kv_state = 0, kv_conv = 0;

    /* Shared transients. */
    rad_buf embed_x = 0, streams = 0, mix_read = 0, mix_h = 0, delta = 0;
    rad_buf ffn_read = 0, ffn_h = 0, ffn_delta = 0;
    rad_buf short_read = 0, short_h = 0;
    rad_buf mlp_gu = 0, mlp_act = 0, sh_gu = 0, sh_act = 0, shared_out = 0, routed_up = 0,
            routed_norm = 0;
    /* Activation code pairs for encoding-driven linears (IQ8R trunk). */
    ActQ    act_mix{}, act_ffn{}, act_short{}, act_routed{}, act_mlp_dense{}, act_mlp_shared{},
            act_dsa_o{};
    rad_buf final_hidden = 0, logit_input = 0, logits = 0;
    rad_weight token = 0, head = 0, final_gain = 0, readout_logit = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_enter = 0, op_final_read = 0, op_final_norm = 0;
    rad_op op_gather = 0, op_head = 0, op_quant_lat = 0, op_cu3 = 0;
    rad_op op_ar_delta = 0, op_ar_ffn = 0, op_ar_lat = 0, op_ar_shared = 0;

    /* GDP shared buffers. */
    rad_buf gdp_proj = 0, gdp_ab = 0, gdp_conv = 0;
    rad_buf gdp_qe = 0, gdp_ke = 0, gdp_ve = 0, gdp_g = 0, gdp_beta = 0, gdp_kkt = 0,
            gdp_oe = 0, gdp_o = 0, gdp_od = 0, gdp_cu3 = 0;

    /* Indexer / DSA shared buffers. */
    rad_buf dsa_q = 0, dsa_k = 0, dsa_v = 0, dsa_o = 0;
    rad_buf idx_h = 0, idx_q_raw = 0, idx_qq = 0, idx_qs = 0;
    rad_buf idx_k_raw = 0, idx_k = 0, idx_kq = 0, idx_ks = 0;
    rad_buf idx_gate_bf = 0, idx_gate = 0;
    rad_buf scores = 0, slots = 0, length = 0, cu_step = 0, cu_part = 0;
    rad_op op_qquant = 0, op_kquant = 0, op_attn = 0;
    rad_op op_gate_cast = 0, op_idx_store = 0, op_kv_store = 0, op_score = 0, op_select = 0;
    rad_op op_cu_fill = 0, op_cu_add0 = 0, op_cu_add = 0;

    /* MoE shared buffers. */
    rad_buf moe_lat_x = 0;
    ActQ    moe_lat{};
    rad_buf moe_route = 0, moe_logits = 0, moe_ids = 0, moe_ew = 0, moe_eoff = 0, moe_ecnt = 0,
            moe_sorted = 0, moe_egu = 0, moe_edn = 0;
    ActQ    moe_eff{};

    std::vector<Block> blocks;

    /* The Pixtral tower and the scatter of its rows into embed_x (off when not declared). */
    PixtralNative vision{};
    ImageRows     inject{};

    /* Speculation: the MTP draft head and its DSA + MoE block at index n_blocks, declared when
     * the deployment drafts with the head (rad_ctx_draft_head). The scalars both kinds of block
     * read, kept for declare_dsa / declare_moe. */
    bool   want_mtp = false, have_mtp = false;
    NcMtp  mtp{};
    Block  mtp_blk{};
    double idx_eps = 1e-6, clamp_scale = 16.0, route_scale = 3.16;
};

static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

/* ------------------------------------------------------------------ helpers */
static rad_op rmsnorm_decl(RadBuilder* b, rad_weight w, rad_buf x, rad_buf y, int64_t n,
                           double eps, int64_t max_tok) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("n", n),
                                   RAD_F64("eps", eps), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w)),
              {x}, {y});
}

static rad_op wide_read_decl(RadBuilder* b, rad_buf h, rad_weight logit, rad_buf x, int64_t n,
                             int64_t hc, int64_t max_tok) {
    return rw(b, RAD_OP(b, "wide_read",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(logit)),
              {h}, {x});
}

static rad_op wide_write_decl(RadBuilder* b, rad_buf h, rad_buf update, rad_weight wlogit,
                              rad_weight rlogit, int64_t n, int64_t hc, double max_forget,
                              int64_t max_tok) {
    return rw(b, RAD_OP(b, "wide_write",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("n", n), RAD_INT("hc", hc),
                                   RAD_F64("max_forget", max_forget), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(wlogit, rlogit)),
              {h, update}, {h});
}

static rad_op add_decl(RadBuilder* b, int64_t n, rad_buf a, rad_buf bb, rad_buf y,
                       int64_t max_tok) {
    return rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_tok), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              {a, bb}, {y});
}

static rad_op clamped_relu2_decl(RadBuilder* b, rad_buf x, rad_buf y, int64_t n, double scale,
                                 int64_t max_rows) {
    return rw(b, RAD_OP(b, "clamped_relu2",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n", n),
                                   RAD_F64("scale", scale), RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              {x}, {y});
}

static rad_op cast_decl(RadBuilder* b, rad_buf x, rad_buf y, int64_t n, const char* from,
                        const char* to, int64_t max_rows) {
    return rw(b, RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n", n),
                                   RAD_STR("from", from), RAD_STR("to", to)),
                        RAD_NOWEIGHTS),
              {x}, {y});
}

static int64_t parse_ints(const char* s, std::vector<int>* out, const char* what) {
    out->clear();
    if (!s || !*s) return RAD_E_INVAL;
    const char* p = s;
    while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;
        char* e = nullptr;
        const long v = std::strtol(p, &e, 10);
        if (e == p) {
            fprintf(stderr, "radiance: nemochonk: %s: bad integer list '%s'\n", what, s);
            return RAD_E_FORMAT;
        }
        out->push_back((int)v);
        p = e;
    }
    return out->empty() ? RAD_E_FORMAT : RAD_OK;
}

static int parse_words(const char* s, std::vector<std::string>* out, const char* what) {
    out->clear();
    if (!s || !*s) return RAD_E_INVAL;
    const char* p = s;
    while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;
        const char* q = p;
        while (*q && *q != ' ') ++q;
        out->emplace_back(p, (size_t)(q - p));
        p = q;
    }
    if (out->empty()) {
        fprintf(stderr, "radiance: nemochonk: %s: empty list\n", what);
        return RAD_E_FORMAT;
    }
    return RAD_OK;
}

static int read_shape(const RadModelMeta* meta, Model& m) {
    m.g.n_layer = meta->n_layers;
    m.g.n_embd = kEmbd;
    m.g.n_ff_all = kMoeFF;
    m.g.n_vocab_all = meta->n_vocab;
    m.g.head_dim = kAttnHeadDim;
    m.g.n_head_all = kAttnHeads;
    m.g.n_head_kv_all = kAttnKV;
    std::vector<int> ml, fl;
    std::vector<std::string> mx, ff;
    int rc;
    if ((rc = parse_ints(rad_meta_gets(meta, "nemochonk.mixer_layers", ""), &ml,
                         "mixer_layers")) < 0)
        return rc;
    if ((rc = parse_ints(rad_meta_gets(meta, "nemochonk.ffn_layers", ""), &fl,
                         "ffn_layers")) < 0)
        return rc;
    if ((rc = parse_words(rad_meta_gets(meta, "nemochonk.mixer_types", ""), &mx,
                          "mixer_types")) < 0)
        return rc;
    if ((rc = parse_words(rad_meta_gets(meta, "nemochonk.ffn_types", ""), &ff,
                          "ffn_types")) < 0)
        return rc;
    if (ml.size() != fl.size() || ml.size() != ff.size() ||
        ml.size() != mx.size() || ml.empty() || (int64_t)ml.size() != m.g.n_layer) {
        fprintf(stderr, "radiance: nemochonk: per-block metadata lengths differ from n_layers=%lld\n",
                (long long)m.g.n_layer);
        return RAD_E_FORMAT;
    }
    m.n_blocks = (int64_t)ml.size();
    m.mix_layer = ml;
    m.ffn_layer = fl;
    m.mixer.clear();
    m.ffn.clear();
    for (int64_t i = 0; i < m.n_blocks; ++i) {
        if (mx[(size_t)i] == "gdp") m.mixer.push_back(0);
        else if (mx[(size_t)i] == "dsa") m.mixer.push_back(1);
        else {
            fprintf(stderr, "radiance: nemochonk: unknown mixer type '%s'\n",
                    mx[(size_t)i].c_str());
            return RAD_E_FORMAT;
        }
        if (ff[(size_t)i] == "none") m.ffn.push_back(0);
        else if (ff[(size_t)i] == "dense") m.ffn.push_back(1);
        else if (ff[(size_t)i] == "moe") m.ffn.push_back(2);
        else {
            fprintf(stderr, "radiance: nemochonk: unknown ffn type '%s'\n",
                    ff[(size_t)i].c_str());
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

static rad_weight map_logit_weight(RadBuilder* b, Names& nm, int block, const char* field,
                                   const char* ckpt) {
    const char* dn = nm.f("blk.%d.%s", block, field);
    if (map_copy(b, dn, ckpt) < 0) return 0;
    return decl_w(b, dn, RAD_BF16, {kStreams}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                  grp_layer(block));
}


/* One DSA sparse-MQA mixer: its KV binding, weights and per-block ops. A trunk block's (checkpoint
 * names under `layers.<mixer layer>`, declared names in the model's scope) and the MTP head's
 * (`mtp_layers.0`, the `mtp` scope, block index n_blocks) are the same declaration; both run
 * through dsa_step and the shared DSA ops declared once in declare(). */
static int declare_dsa(RadBuilder* b, Model& m, Names& nm, Block& bl, int64_t bi, const char* pre) {
    /* A LinearQ scopes its base itself (`<scope>.<base>.weight`), so its base is unscoped
     * (Names::ckpt only pools the string); every other declared name takes the scope here. */
    const Geom& g = m.g;
    const int64_t T = m.T, E = m.E;
    const int64_t qa_l = m.local_heads_dsa * kAttnHeadDim;
    const double idx_eps = m.idx_eps;
    const RadWeightGroup grp = grp_layer((int)bi);
    RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)bi, m.kv_attn));
    RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)bi, m.kv_index));
    int lrc = bl.lq_q.declare(b, nm, g, nm.ckpt("blk.%lld.dsa_wq", (long long)bi), qa_l, E,
                              RAD_SHARD_ROW, grp,
                              {nm.ckpt("%s.attention.wq.weight", pre)},
                              m.act_mix, m.dsa_q);
    if (lrc != RAD_OK) return lrc;
    lrc = bl.lq_k.declare(b, nm, g, nm.ckpt("blk.%lld.dsa_wk", (long long)bi),
                          kAttnHeadDim, E, RAD_SHARD_NONE, grp,
                          {nm.ckpt("%s.attention.wk.weight", pre)},
                          m.act_mix, m.dsa_k);
    if (lrc != RAD_OK) return lrc;
    lrc = bl.lq_v.declare(b, nm, g, nm.ckpt("blk.%lld.dsa_wv", (long long)bi),
                          kAttnHeadDim, E, RAD_SHARD_NONE, grp,
                          {nm.ckpt("%s.attention.wv.weight", pre)},
                          m.act_mix, m.dsa_v);
    if (lrc != RAD_OK) return lrc;
    lrc = bl.lq_o.declare(b, nm, g, nm.ckpt("blk.%lld.dsa_wo", (long long)bi), E, qa_l,
                          RAD_SHARD_COL, grp,
                          {nm.ckpt("%s.attention.wo.weight", pre)},
                          m.act_dsa_o, m.delta);
    if (lrc != RAD_OK) return lrc;
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_qn_w", (long long)bi),
                          nm.ckpt("%s.attention.indexer.q_input_norm.weight", pre)));
    bl.idx_qn_w = decl_w(b, nm.f("blk.%lld.idx_qn_w", (long long)bi), RAD_F32, {E},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_qn_b", (long long)bi),
                          nm.ckpt("%s.attention.indexer.q_input_norm.bias", pre)));
    bl.idx_qn_b = decl_w(b, nm.f("blk.%lld.idx_qn_b", (long long)bi), RAD_F32, {E},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_wqb.weight", (long long)bi),
                          nm.ckpt("%s.attention.indexer.wq_b.weight", pre)));
    bl.idx_wqb = decl_w(b, nm.f("blk.%lld.idx_wqb.weight", (long long)bi), RAD_BF16,
                        {kIdxHeads * kIdxDim, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp);
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_wk.weight", (long long)bi),
                          nm.ckpt("%s.attention.indexer.wk.weight", pre)));
    bl.idx_wk = decl_w(b, nm.f("blk.%lld.idx_wk.weight", (long long)bi), RAD_BF16,
                       {kIdxDim, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_kn_w", (long long)bi),
                          nm.ckpt("%s.attention.indexer.k_norm.weight", pre)));
    bl.idx_kn_w = decl_w(b, nm.f("blk.%lld.idx_kn_w", (long long)bi), RAD_F32, {kIdxDim},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_kn_b", (long long)bi),
                          nm.ckpt("%s.attention.indexer.k_norm.bias", pre)));
    bl.idx_kn_b = decl_w(b, nm.f("blk.%lld.idx_kn_b", (long long)bi), RAD_F32, {kIdxDim},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.idx_wproj.weight", (long long)bi),
                          nm.ckpt("%s.attention.indexer.weights_proj.weight", pre)));
    bl.idx_wproj = decl_w(b, nm.f("blk.%lld.idx_wproj.weight", (long long)bi), RAD_BF16,
                          {kIdxHeads, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    if (!bl.lq_q.op || !bl.lq_k.op || !bl.lq_v.op || !bl.lq_o.op || !bl.idx_qn_w ||
        !bl.idx_qn_b || !bl.idx_wqb || !bl.idx_wk || !bl.idx_kn_w || !bl.idx_kn_b ||
        !bl.idx_wproj)
        return RAD_E_INVAL;
    bl.op_qn = rw(b, RAD_OP(b, "layernorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                       RAD_F64("eps", idx_eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(bl.idx_qn_w, bl.idx_qn_b)),
                  {m.mix_h}, {m.idx_h});
    bl.op_wqb = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, T),
                                        RAD_INT("N", kIdxHeads * kIdxDim),
                                        RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(bl.idx_wqb)),
                   {m.idx_h}, {m.idx_q_raw});
    bl.op_wk_g = rw(b, RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", kIdxDim),
                                         RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(bl.idx_wk)),
                    {m.mix_h}, {m.idx_k_raw});
    bl.op_kn = rw(b, RAD_OP(b, "layernorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                       RAD_F64("eps", idx_eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(bl.idx_kn_w, bl.idx_kn_b)),
                  {m.idx_k_raw}, {m.idx_k});
    bl.op_idx_gate = rw(b, RAD_OP(b, "gemm_nt",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T),
                                             RAD_INT("N", kIdxHeads), RAD_INT("K", E),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_WEIGHTS(bl.idx_wproj)),
                        {m.mix_h}, {m.idx_gate_bf});
    if (!bl.op_qn || !bl.op_wqb || !bl.op_wk_g || !bl.op_kn || !bl.op_idx_gate)
        return RAD_E_INVAL;
    return RAD_OK;
}

/* One latent shortcut MoE FFN (routed adapters, MXFP4 experts through MoeQ, shared expert and the
 * join into ffn_delta), for a trunk block (`layers.<ffn layer>`) or the MTP head (`mtp_layers.0`)
 * as declare_dsa. */
static int declare_moe(RadBuilder* b, Model& m, Names& nm, Block& bl, int64_t bi, const char* pre) {
    const Geom& g = m.g;
    const int64_t T = m.T, E = m.E;
    const double clamp_scale = m.clamp_scale, route_scale = m.route_scale;
    const RadWeightGroup grp = grp_layer((int)bi);
    const int64_t local_sh = kMoeFF / g.world;
    int lrc = bl.lq_moe_down.declare(b, nm, g, nm.ckpt("blk.%lld.moe_down", (long long)bi),
                                     kMoeLatent, E, RAD_SHARD_NONE, grp,
                                     {nm.ckpt("%s.routed_expert_down_proj.weight", pre)},
                                     m.act_short, m.moe_lat_x);
    if (lrc != RAD_OK) return lrc;
    lrc = bl.lq_moe_up.declare(b, nm, g, nm.ckpt("blk.%lld.moe_up", (long long)bi),
                               E, kMoeLatent, RAD_SHARD_NONE, grp,
                               {nm.ckpt("%s.routed_expert_up_proj.weight", pre)},
                               m.act_routed, m.routed_up);
    if (lrc != RAD_OK) return lrc;
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.routed_norm.weight", (long long)bi),
                          nm.ckpt("%s.routed_expert_norm.weight", pre)));
    bl.routed_norm_w = decl_w(b, nm.f("blk.%lld.routed_norm.weight", (long long)bi),
                              RAD_F32, {kMoeLatent}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                              grp);
    lrc = bl.lq_sw1.declare(b, nm, g, nm.ckpt("blk.%lld.shared_w1", (long long)bi),
                            local_sh, E, RAD_SHARD_ROW, grp,
                            {nm.ckpt("%s.shared_experts.w1.weight", pre)},
                            m.act_ffn, m.sh_gu);
    if (lrc != RAD_OK) return lrc;
    lrc = bl.lq_sw2.declare(b, nm, g, nm.ckpt("blk.%lld.shared_w2", (long long)bi),
                            E, local_sh, RAD_SHARD_COL, grp,
                            {nm.ckpt("%s.shared_experts.w2.weight", pre)},
                            m.act_mlp_shared, m.shared_out);
    if (lrc != RAD_OK) return lrc;
    if (!bl.lq_moe_down.op || !bl.lq_moe_up.op || !bl.routed_norm_w || !bl.lq_sw1.op ||
        !bl.lq_sw2.op)
        return RAD_E_INVAL;
    bl.op_routed_norm = rmsnorm_decl(b, bl.routed_norm_w, m.moe_lat_x, m.routed_norm,
                                     kMoeLatent, g.eps, T);
    bl.op_sw_act = clamped_relu2_decl(b, m.sh_gu, m.sh_act, local_sh, clamp_scale, T);
    bl.op_join = add_decl(b, E, m.routed_up, m.shared_out, m.ffn_delta, T);
    if (!bl.op_routed_norm || !bl.op_sw_act || !bl.op_join)
        return RAD_E_INVAL;

    /* Route the experts through MoeQ. */
    MoeQ::Src ms{};
    MoeQ::Config& c = ms.cfg;
    const int64_t ne_local = kMoeExperts / g.world;
    const int64_t base = g.rank * ne_local;
    c.n_expert = ne_local;
    c.n_expert_all = kMoeExperts;
    c.expert_base = base;
    c.top_k = kMoeTopK;
    c.n_ff_exp = kMoeFF;
    c.ungated = 1;
    c.relu2_clamp = clamp_scale;
    c.allow_mxfp4 = 1;
    c.sigmoid_router = 1;
    c.router_k = E;
    c.norm_topk = 1;
    c.route_scale = route_scale;
    c.no_reduce = 1;
    c.rows = m.moe_rows;
    c.probed_expert = base;
    ms.norm = nullptr;
    ms.router = nm.ckpt("%s.gate.weight", pre);
    ms.router_bias = nm.ckpt("%s.router_biases", pre);
    ms.experts = nm.ckpt("%s.experts", pre);
    ms.expert_up = "w1";
    ms.expert_down = "w2";
    ms.expert_gate = nullptr;
    Geom ge = g;
    ge.n_embd = kMoeLatent;
    ge.n_ff_all = kMoeFF;
    ge.w_bf16 = false;
    MoeQ::Wire mw{};
    mw.h = m.moe_lat;
    mw.route = m.moe_route;
    mw.logits = m.moe_logits;
    mw.ids = m.moe_ids;
    mw.ew = m.moe_ew;
    mw.eoff = m.moe_eoff;
    mw.ecnt = m.moe_ecnt;
    mw.sorted = m.moe_sorted;
    mw.egu = m.moe_egu;
    mw.eff = m.moe_eff;
    mw.edn = m.moe_edn;
    int prc = MoeQ::probe(b, nm, (int)bi, ms, &ms.cfg);
    if (prc < 0) return prc;
    if ((prc = bl.moe.declare(b, nm, ge, (int)bi, mw, ms, false, false)) < 0)
        return prc;
    return RAD_OK;
}

/* The MTP head this plugin serves (params.json `mtp`): one layer, megatron input norms, a NoPE
 * sparse-attention mixer whose indexer has the trunk's geometry, and a shortcut MoE at the trunk's
 * MoE geometry. A missing `mtp.*` key reads as the release's value; a stated different one is
 * refused by name. Upstream #1394's check_mtp. */
static int check_mtp(const RadModelMeta* meta, int max_spec) {
    auto has = [&](const char* k) { return rad_meta_gets(meta, k, nullptr) != nullptr; };
    auto str_is = [&](const char* k, const char* v) {
        return !has(k) || std::strcmp(rad_meta_gets(meta, k, ""), v) == 0;
    };
    auto int_is = [&](const char* k, int64_t v) {
        return !has(k) || rad_meta_geti(meta, k, v) == v;
    };
    /* A flag that is absent, or false ("0"); a null JSON value is dropped by the flattening. */
    auto off = [&](const char* k) { return !has(k) || rad_meta_geti(meta, k, 0) == 0; };
    auto on = [&](const char* k) { return !has(k) || rad_meta_geti(meta, k, 1) != 0; };
    if (rad_meta_geti(meta, "mtp.n_layers", 0) == 0) {
        fprintf(stderr, "radiance: nemochonk: --num-speculative-tokens %d and the checkpoint "
                        "carries no MTP head (mtp.n_layers); serve with 0, or draft by prompt "
                        "lookup (--spec-ngram)\n", max_spec);
        return RAD_E_UNSUPPORTED;
    }
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "one MTP layer (mtp.n_layers 1)", rad_meta_geti(meta, "mtp.n_layers", 0) == 1 },
        { "megatron input norms (mtp.norm_strategy)", str_is("mtp.norm_strategy", "megatron") },
        { "a shortcut MoE layer (mtp.is_moe, mtp.shortcut_moe)",
          on("mtp.is_moe") && on("mtp.shortcut_moe") },
        { "NoPE attention (mtp.nope)",
          str_is("mtp.nope", "nope") && int_is("mtp.dsa.rope_head_dim", 0) },
        { "an indexer of 4 heads x 128, top-2048, norm eps 1e-6, unshared, fp8",
          int_is("mtp.dsa.n_heads", kIdxHeads) && int_is("mtp.dsa.head_dim", kIdxDim) &&
              int_is("mtp.dsa.topk", kTopk) &&
              (!has("mtp.dsa.norm_eps") || rad_meta_getf(meta, "mtp.dsa.norm_eps", 0.0) == 1e-6) &&
              !has("mtp.dsa.sharing") && off("mtp.dsa.ssmax_scaling") && on("mtp.dsa.fp8_indexer") &&
              off("mtp.dsa.fp8_kv_cache") },
        { "the trunk's last layer as its input (mtp.target_activation_layers -1)",
          str_is("mtp.target_activation_layers", "-1") },
        { "a sequential MTP head (no mtp.dspark, no ragged attention)",
          off("mtp.dspark") && !has("mtp.ragged_attention") },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: nemochonk: the MTP head served is %s, and the checkpoint's "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* The MTP head (rad_block_nemochonk_mtp.h) around its DSA mixer and latent shortcut MoE at block
 * index n_blocks: the trunk's own declarations (declare_dsa, declare_moe) over the same scratch,
 * binding the same core and index cache groups at its own layer, its weights under
 * `mtp_layers.0` and its declared names under the `mtp` scope. Declared after every trunk block,
 * in the order a draft pass issues it. */
static int declare_mtp(RadBuilder* b, Model& m) {
    const int l = (int)m.n_blocks;
    NcMtp::Wire w;
    w.final_hidden = m.final_hidden;
    w.logits = m.logits;
    w.attn_in = m.mix_h;
    w.attn_out = m.delta;
    w.routed_in = m.short_h;
    w.shared_in = m.ffn_h;
    w.moe_out = m.ffn_delta;
    w.token = m.token;
    w.head = m.head;
    w.images = m.vision.on;   /* declared before the blocks, so known here */
    Block& bl = m.mtp_blk;
    bl = Block{};
    bl.mixer_layer = bl.ffn_layer = l;
    bl.mixer = 1;
    bl.ffn = 2;
    RAD_ARCH_TRY(m.mtp.declare_inputs(b, m.g, w, l));
    RAD_ARCH_TRY(declare_dsa(b, m, m.mtp.nm, bl, l, NcMtp::kPre));
    RAD_ARCH_TRY(m.mtp.declare_join(b));
    RAD_ARCH_TRY(declare_moe(b, m, m.mtp.nm, bl, l, NcMtp::kPre));
    RAD_ARCH_TRY(m.mtp.declare_head(b));
    m.have_mtp = true;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    Model& m = *slot;
    Names& nm = m.nm;
    nm = Names(ctx->scope);
    Geom& g = m.g;
    int rc;
    if ((rc = read_shape(meta, m)) < 0) return rc;
    if ((rc = geom_from(g, meta, ctx, "bf16", RAD_BF16)) < 0) return rc;
    if (g.world != 1 && g.world != 2 && g.world != 4) {
        fprintf(stderr, "radiance: nemochonk: --tp %d; this bring-up supports 1, 2 or 4 ranks\n",
                g.world);
        return RAD_E_UNSUPPORTED;
    }
    /* Speculation: every verify runs the GDP blocks in the anchor form, whose record block holds
     * a whole window (rad_gdp_anchor.h); the MTP head is declared when the deployment drafts with
     * it (not under --spec-ngram, and not when nothing speculates). */
    if (g.max_spec > 0 && g.max_spec + 1 > rad_gdp_anchor_tmax(kGdpHeadK, kGdpHeadV, kGdpU)) {
        fprintf(stderr, "radiance: nemochonk: --num-speculative-tokens %d: a GDP block's anchor "
                        "state holds %lld records, so the verify window is at most %lld rows "
                        "(num-speculative-tokens <= %lld)\n", g.max_spec,
                (long long)rad_gdp_anchor_tmax(kGdpHeadK, kGdpHeadV, kGdpU),
                (long long)rad_gdp_anchor_tmax(kGdpHeadK, kGdpHeadV, kGdpU),
                (long long)rad_gdp_anchor_tmax(kGdpHeadK, kGdpHeadV, kGdpU) - 1);
        return RAD_E_UNSUPPORTED;
    }
    m.want_mtp = rad_ctx_draft_head(ctx) != 0;
    if (m.want_mtp) {
        if ((rc = check_mtp(meta, ctx->max_spec)) < 0) return rc;
        /* A container converted before the head was declared (or with --max-spec 0) has none of
         * its tensors; refused by name rather than left to the missing weight. Asked through
         * mtp_linear's name map, which the head's declare reuses. rad-convert reads the
         * checkpoint, which has it. */
        m.mtp.scope(ctx->scope);
        RAD_ARCH_TRY(m.mtp.map_eh(b));
        RadEncoding e{};
        if (!weight_enc(b, m.mtp.nm.f("eh_proj.weight"), &e)) {
            fprintf(stderr, "radiance: nemochonk: --num-speculative-tokens %d and the container "
                            "has no MTP head (mtp_linear, mtp_layers.0.*: converted with "
                            "--max-spec 0, or before the head was declared); serve with 0, or "
                            "draft by prompt lookup (--spec-ngram)\n", ctx->max_spec);
            return RAD_E_UNSUPPORTED;
        }
    }
    if (rad_meta_geti(meta, "nemochonk.gdp_heads", 0) != kGdpHeads ||
        rad_meta_geti(meta, "nemochonk.attn_heads", 0) != kAttnHeads ||
        rad_meta_geti(meta, "nemochonk.index_heads_padded", 0) != kIdxHeadsPadMeta ||
        rad_meta_geti(meta, "nemochonk.wide_streams", 0) != kStreams ||
        rad_meta_geti(meta, "nemochonk.moe_latent", 0) != kMoeLatent ||
        rad_meta_geti(meta, "nemochonk.dense_width", 0) != kDenseFF) {
        fprintf(stderr, "radiance: nemochonk: the checkpoint's geometry is not the Mistral 5 "
                        "Nano release this plugin serves\n");
        return RAD_E_UNSUPPORTED;
    }
    g.eps = meta->rms_eps;
    g.theta = meta->rope_theta;
    g.w_bf16 = false;
    g.i8_group = RAD_I8_GROUP_WIDE;
    m.T = g.max_tok;
    m.E = g.n_embd;
    m.local_heads_gdp = kGdpHeads / g.world;
    m.local_heads_dsa = kAttnHeads / g.world;
    const int64_t T = m.T, E = m.E;
    const int64_t Hg = m.local_heads_gdp, Ha = m.local_heads_dsa;
    const int64_t q_l = Hg * kGdpHeadK, k_l = Hg * kGdpU * kGdpHeadK,
                  v_l = Hg * kGdpU * kGdpHeadV, gate_l = Hg * kGdpHeadV;
    const int64_t conv_l = q_l + k_l + v_l, in_l = conv_l + gate_l, ab_l = Hg * (1 + kGdpU);
    const int64_t qa_l = Ha * kAttnHeadDim;
    const double max_forget = rad_meta_getf(meta, "nemochonk.wide_max_forget", 0.1);
    const double clamp_scale = rad_meta_getf(meta, "nemochonk.moe_clamp", 16.0);
    const double route_scale = rad_meta_getf(meta, "nemochonk.moe_route_scale", 3.16);
    const double idx_eps = rad_meta_getf(meta, "nemochonk.index_norm_eps", 1e-6);
    m.idx_eps = idx_eps;
    m.clamp_scale = clamp_scale;
    m.route_scale = route_scale;

    /* ---- KV groups ---------------------------------------------------------- */
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = kAttnHeadDim;
        m.kv_attn = rad_decl_kv_group(b, nm.f("kv_attn"), &d);
        if (!m.kv_attn) return RAD_E_INVAL;
        if (g.world > 1) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_attn));
        d = {};
        d.kind = RAD_KV_FULL;
        d.dtype = RAD_U8;
        d.n_head_kv = 1;
        d.head_dim = 132 / 2;
        m.kv_index = rad_decl_kv_group(b, nm.f("kv_index"), &d);
        if (!m.kv_index) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_kv_group_dense_read(b, m.kv_index));
        if (g.world > 1) RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_index));
        d = {};
        d.kind = RAD_KV_LINEAR;
        d.dtype = RAD_F32;
        d.n_head_kv = Hg;
        d.state_dim[0] = kGdpHeadV;
        d.state_dim[1] = kGdpHeadK;
        m.kv_state = rad_decl_kv_group(b, nm.f("kv_gdp_state"), &d);
        d = {};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = conv_l;
        d.conv_width = kGdpConv;
        m.kv_conv = rad_decl_kv_group(b, nm.f("kv_gdp_conv"), &d);
        if (!m.kv_state || !m.kv_conv) return RAD_E_INVAL;
    }

    /* ---- Vocabulary edges and final read ------------------------------------ */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("tok_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("output.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("wide_readout.read_logit"),
                          nm.ckpt("wide_residual_readout.read_logit")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, E}, RAD_ACCESS_VOCAB,
                     RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"), RAD_BF16, {g.n_vocab, E}, RAD_ACCESS_VOCAB,
                    RAD_SHARD_ROW, grp_model());
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {E}, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    m.readout_logit = decl_w(b, nm.f("wide_readout.read_logit"), RAD_BF16, {kStreams},
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (!m.token || !m.head || !m.final_gain || !m.readout_logit) return RAD_E_INVAL;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    m.embed_x = bf("embed_x", {T, E});
    m.streams = bf("streams", {T, kStreams * E});
    m.mix_read = bf("mix_read", {T, E});
    m.mix_h = bf("mix_h", {T, E});
    m.delta = bf("delta", {T, E});
    m.ffn_read = bf("ffn_read", {T, E});
    m.ffn_h = bf("ffn_h", {T, E});
    m.ffn_delta = bf("ffn_delta", {T, E});
    m.short_read = bf("short_read", {T, E});
    m.short_h = bf("short_h", {T, E});
    m.shared_out = bf("shared_out", {T, E});
    m.routed_up = bf("routed_up", {T, E});
    m.routed_norm = bf("routed_norm", {T, kMoeLatent});
    m.mlp_gu = bf("mlp_gu", {T, kDenseFF / g.world});
    m.mlp_act = bf("mlp_act", {T, kDenseFF / g.world});
    m.sh_gu = bf("sh_gu", {T, kMoeFF / g.world});
    m.sh_act = bf("sh_act", {T, kMoeFF / g.world});
    /* Kept from the trunk step to the MTP head's history pass, which gathers its rows. */
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, {T, E},
                            m.want_mtp ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    m.logit_input = bf("logit_input", {g.max_logit_rows, E});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    if (!m.embed_x || !m.streams || !m.mix_read || !m.mix_h || !m.delta || !m.ffn_read ||
        !m.ffn_h || !m.ffn_delta || !m.short_read || !m.short_h || !m.shared_out ||
        !m.routed_up || !m.routed_norm || !m.mlp_gu || !m.mlp_act || !m.sh_gu || !m.sh_act ||
        !m.final_hidden || !m.logit_input || !m.logits)
        return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                         RAD_INT("vocab_offset", g.vocab_off)),
                              RAD_WEIGHTS(m.token)),
                   {}, {m.embed_x});
    /* Images: the tower (its layer groups after the blocks', one left for an MTP layer), then
     * the scatter of its rows over the [IMG] placeholders, declared between the lookup and its
     * exact reduce, in the order step() issues them. */
    RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, E, (int)m.n_blocks + 1));
    if (m.vision.on) {
        RAD_ARCH_TRY(m.inject.declare(b, T, E, m.embed_x));
        rad_note(b, "nemochonk: Pixtral tower on (%lld blocks, width %lld, %lld patches a pass)",
                 (long long)m.vision.depth, (long long)m.vision.width, (long long)m.vision.P);
    }
    if (g.world > 1) m.op_embed_ar = decl_all_reduce_exact(b, g, m.embed_x, E, T, "bf16");
    m.op_enter = rw(b, RAD_OP(b, "hc_enter",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                         RAD_INT("hc", kStreams), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    {m.embed_x}, {m.streams});
    if (!m.op_embed || !m.op_enter) return RAD_E_INVAL;

    /* ---- MoE shared buffers -------------------------------------------------- */
    m.moe_rows = T < 512 ? T : 512;
    if (m.moe_rows < 1) return RAD_E_INVAL;
    m.moe_lat_x = bf("moe_lat_x", {T, kMoeLatent});
    m.moe_lat = {};
    m.moe_lat.x = m.moe_lat_x;
    m.moe_lat.group = 32;
    m.moe_lat.ue8m0 = true;
    RAD_ARCH_TRY(m.moe_lat.declare_qs(b, nm, g, "moe_lat", kMoeLatent));
    m.op_quant_lat = rw(b, RAD_OP(b, "quant_act_fp8",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kMoeLatent),
                                             RAD_INT("group", 32), RAD_STR("dtype", "bf16"),
                                             RAD_INT("ue8m0", 1)),
                                  RAD_NOWEIGHTS),
                        {m.moe_lat_x}, {m.moe_lat.q, m.moe_lat.s});
    m.moe_route = m.short_h;
    m.moe_logits = decl_b(b, nm.f("moe_logits"), RAD_F32, {T, kMoeExperts});
    m.moe_ids = decl_b(b, nm.f("moe_ids"), RAD_I32, {T, kMoeTopK});
    m.moe_ew = decl_b(b, nm.f("moe_ew"), RAD_F32, {T, kMoeTopK});
    const int64_t ne_local = kMoeExperts / g.world;
    m.moe_eoff = decl_b(b, nm.f("moe_eoff"), RAD_I32, {ne_local + 1});
    m.moe_ecnt = decl_b(b, nm.f("moe_ecnt"), RAD_I32, {ne_local}, RAD_BUF_PERSIST);
    m.moe_sorted = decl_b(b, nm.f("moe_sorted"), RAD_I32, {m.moe_rows * kMoeTopK});
    m.moe_egu = decl_b(b, nm.f("moe_egu"), RAD_BF16, {m.moe_rows * kMoeTopK, kMoeFF});
    m.moe_edn = decl_b(b, nm.f("moe_edn"), RAD_BF16, {m.moe_rows * kMoeTopK, kMoeLatent});
    m.moe_eff = {};
    m.moe_eff.x = decl_b(b, nm.f("moe_eff_x"), RAD_BF16, {m.moe_rows * kMoeTopK, kMoeFF});
    m.moe_eff.group = 32;
    m.moe_eff.ue8m0 = true;
    RAD_ARCH_TRY(m.moe_eff.declare_qs(b, nm, g, "moe_eff", kMoeFF, m.moe_rows * kMoeTopK));
    if (!m.moe_lat_x || !m.op_quant_lat || !m.moe_logits || !m.moe_ids || !m.moe_ew ||
        !m.moe_eoff || !m.moe_ecnt || !m.moe_sorted || !m.moe_egu || !m.moe_edn ||
        !m.moe_eff.x)
        return RAD_E_INVAL;

    if (g.world > 1) {
        m.op_ar_delta = decl_all_reduce(b, g, m.delta, E, T, "bf16");
        m.op_ar_ffn = decl_all_reduce(b, g, m.ffn_delta, E, T, "bf16");
        m.op_ar_lat = decl_all_reduce(b, g, m.moe_lat_x, kMoeLatent, T, "bf16");
        m.op_ar_shared = decl_all_reduce(b, g, m.shared_out, E, T, "bf16");
        if (!m.op_ar_delta || !m.op_ar_ffn || !m.op_ar_lat || !m.op_ar_shared)
            return RAD_E_INVAL;
    }

    /* ---- GDP shared buffers ------------------------------------------------ */
    m.gdp_proj = bf("gdp_proj", {T, in_l});
    m.gdp_ab = bf("gdp_ab", {T, ab_l});
    m.gdp_conv = bf("gdp_conv", {T, conv_l});
    m.gdp_qe = bf("gdp_qe", {3 * T, Hg, kGdpHeadK});
    m.gdp_ke = bf("gdp_ke", {3 * T, Hg, kGdpHeadK});
    m.gdp_ve = bf("gdp_ve", {3 * T, Hg, kGdpHeadV});
    m.gdp_g = decl_b(b, nm.f("gdp_g"), RAD_F32, {3 * T, Hg});
    m.gdp_beta = decl_b(b, nm.f("gdp_beta"), RAD_F32, {3 * T, Hg});
    m.gdp_kkt = bf("gdp_kkt", {3 * T, Hg, 64});
    m.gdp_oe = bf("gdp_oe", {3 * T, Hg, kGdpHeadV});
    m.gdp_o = bf("gdp_o", {T, Hg, kGdpHeadV});
    m.gdp_od = bf("gdp_od", {T, Hg, kGdpHeadV});
    m.gdp_cu3 = decl_b(b, nm.f("gdp_cu3"), RAD_I32, {g.max_seqs + 1});
    m.op_cu3 = rw(b, RAD_OP(b, "cu_mul",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("mult", 3)),
                            RAD_NOWEIGHTS),
                  {}, {m.gdp_cu3});
    if (!m.gdp_proj || !m.gdp_ab || !m.gdp_conv || !m.gdp_qe || !m.gdp_ke || !m.gdp_ve ||
        !m.gdp_g || !m.gdp_beta || !m.gdp_kkt || !m.gdp_oe || !m.gdp_o || !m.gdp_od ||
        !m.gdp_cu3 || !m.op_cu3)
        return RAD_E_INVAL;

    /* ---- DSA / indexer shared buffers and layer-independent ops ------------ */
    m.dsa_q = bf("dsa_q", {T, qa_l});
    m.dsa_k = bf("dsa_k", {T, kAttnHeadDim});
    m.dsa_v = bf("dsa_v", {T, kAttnHeadDim});
    m.dsa_o = bf("dsa_o", {T, qa_l});
    m.idx_h = bf("idx_h", {T, E});
    /* The indexer query [T, 4 * 128] and its codes and per-(token, head) scales [T, 4]: the
     * [T, H * n] layout dsa_token_score reads at heads 4, no padding heads. */
    m.idx_q_raw = bf("idx_q_raw", {T, kIdxHeads * kIdxDim});
    m.idx_qq = decl_b(b, nm.f("idx_qq"), RAD_F8E4M3, {T, kIdxHeads * kIdxDim});
    m.idx_qs = decl_b(b, nm.f("idx_qs"), RAD_F32, {T, kIdxHeads});
    m.idx_k_raw = bf("idx_k_raw", {T, kIdxDim});
    m.idx_k = bf("idx_k", {T, kIdxDim});
    m.idx_kq = decl_b(b, nm.f("idx_kq"), RAD_F8E4M3, {T, kIdxDim});
    m.idx_ks = decl_b(b, nm.f("idx_ks"), RAD_F32, {T, 1});
    m.idx_gate_bf = bf("idx_gate_bf", {T, kIdxHeads});
    m.idx_gate = decl_b(b, nm.f("idx_gate"), RAD_F32, {T, kIdxHeads});
    m.score_cols = ((g.max_ctx + kKVBlock - 1) / kKVBlock) * kKVBlock;
    if (m.score_cols <= 0) return RAD_E_INVAL;
    {
        const int64_t cap = kScoreMaxBytes / (m.score_cols * (int64_t)sizeof(float));
        m.score_rows = cap < 1 ? 1 : cap;
    }
    m.scores = decl_b(b, nm.f("dsa_scores"), RAD_F32, {m.score_rows, m.score_cols});
    m.slots = decl_b(b, nm.f("dsa_slots"), RAD_I32, {T, kTopk});
    m.length = decl_b(b, nm.f("dsa_length"), RAD_I32, {T});
    m.cu_step = decl_b(b, nm.f("dsa_cu_step"), RAD_I32, {1});
    m.cu_part = decl_b(b, nm.f("dsa_cu_part"), RAD_I32, {g.max_seqs + 1});
    if (!m.dsa_q || !m.dsa_k || !m.dsa_v || !m.dsa_o ||
        !m.idx_h || !m.idx_q_raw || !m.idx_qq || !m.idx_qs || !m.idx_k_raw || !m.idx_k ||
        !m.idx_kq || !m.idx_ks || !m.idx_gate_bf || !m.idx_gate || !m.scores || !m.slots ||
        !m.length || !m.cu_step || !m.cu_part)
        return RAD_E_INVAL;

    /* Activation int8 pairs for IQ8R linears (group 256). A bf16 linears reads only `x`. */
    auto decl_act = [&](ActQ& a, const char* name, rad_buf x, int64_t n) -> int {
        a = ActQ{};
        a.x = x;
        a.group = RAD_SCALE_GROUP;
        a.ue8m0 = false;
        a.q8_fed = false;
        a.q8_rot = false;
        return a.declare_qs(b, nm, g, name, n, 0, true, false, RAD_I8_GROUP_WIDE);
    };
    RAD_ARCH_TRY(decl_act(m.act_mix, "act_mix", m.mix_h, E));
    RAD_ARCH_TRY(decl_act(m.act_ffn, "act_ffn", m.ffn_h, E));
    RAD_ARCH_TRY(decl_act(m.act_short, "act_short", m.short_h, E));
    RAD_ARCH_TRY(decl_act(m.act_routed, "act_routed", m.routed_norm, kMoeLatent));
    RAD_ARCH_TRY(decl_act(m.act_mlp_dense, "act_mlp_dense", m.mlp_act, kDenseFF / g.world));
    RAD_ARCH_TRY(decl_act(m.act_mlp_shared, "act_mlp_shared", m.sh_act, kMoeFF / g.world));
    RAD_ARCH_TRY(decl_act(m.act_dsa_o, "act_dsa_o", m.dsa_o, qa_l));

    /* One E4M3 group a (token, head): the 4 heads' codes and scales, bit for bit what the padded
     * 16-head row held in its first four groups. */
    m.op_qquant = rw(b, RAD_OP(b, "quant_act_fp8",
                               RAD_PARAMS(RAD_RANGE("M", 1, T),
                                          RAD_INT("n", kIdxHeads * kIdxDim),
                                          RAD_INT("group", kIdxDim), RAD_STR("dtype", "bf16"),
                                          RAD_INT("ue8m0", 1)),
                               RAD_NOWEIGHTS),
                     {m.idx_q_raw}, {m.idx_qq, m.idx_qs});
    m.op_kquant = rw(b, RAD_OP(b, "quant_act_fp8",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                          RAD_INT("group", kIdxDim), RAD_STR("dtype", "bf16"),
                                          RAD_INT("ue8m0", 1)),
                               RAD_NOWEIGHTS),
                     {m.idx_k}, {m.idx_kq, m.idx_ks});
    m.op_gate_cast = cast_decl(b, m.idx_gate_bf, m.idx_gate, kIdxHeads, "bf16", "f32", T);
    m.op_kv_store = rw(b, RAD_OP(b, "kv_store",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T),
                                            RAD_INT("head_dim", kAttnHeadDim),
                                            RAD_INT("n_head_kv", 1), RAD_INT("block_size", kKVBlock),
                                            RAD_STR("kv_dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       {m.dsa_k, m.dsa_v}, {});
    m.op_idx_store = rw(b, RAD_OP(b, "dsa_index_store",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                             RAD_INT("block_size", kIdxBlock)),
                                  RAD_NOWEIGHTS),
                        {m.idx_kq, m.idx_ks}, {});
    /* Sparse MQA over the selected slots: this rank's Ha query heads of 256, read in place from
     * dsa_q, against the one replicated K/V head the cache rows hold as [K 256 | V 256] (kv_store
     * at n_head_kv 1); out [T, Ha * 256] straight into wo's input. No RoPE (NoPE). */
    m.op_attn = rw(b, RAD_OP(b, "mqa_attn_sparse",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", Ha),
                                        RAD_INT("head_dim", kAttnHeadDim),
                                        RAD_INT("block_size", kKVBlock), RAD_F64("scale", 1.0 / 16.0),
                                        RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   {m.dsa_q, m.slots, m.length}, {m.dsa_o});
    m.op_score = rw(b, RAD_OP(b, "dsa_token_score",
                              RAD_PARAMS(RAD_RANGE("M", 1, m.score_rows), RAD_INT("n", kIdxDim),
                                         RAD_INT("heads", kIdxHeads), RAD_INT("window", 0),
                                         RAD_INT("block_size", kIdxBlock), RAD_INT("seqs", g.max_seqs),
                                         RAD_STR("dtype", "fp8_e4m3")),
                              RAD_NOWEIGHTS),
                    {m.idx_qq, m.idx_qs, m.idx_gate}, {m.scores});
    m.op_select = rw(b, RAD_OP(b, "dsa_token_select",
                               RAD_PARAMS(RAD_RANGE("M", 1, m.score_rows), RAD_INT("topk", kTopk),
                                          RAD_INT("window", 0), RAD_INT("block_size", kKVBlock),
                                          RAD_INT("seqs", g.max_seqs)),
                               RAD_NOWEIGHTS),
                     {m.scores}, {m.slots, m.length});
    if (m.op_score) RAD_ARCH_TRY(rad_op_reads(b, m.op_score, &m.cu_part, 1));
    if (m.op_select) RAD_ARCH_TRY(rad_op_reads(b, m.op_select, &m.cu_part, 1));
    m.op_cu_fill = rw(b, RAD_OP(b, "fill",
                                RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                           RAD_STR("dtype", "i32"),
                                           RAD_F64("value", -(double)m.score_rows)),
                                RAD_NOWEIGHTS),
                      {}, {m.cu_step});
    m.op_cu_add0 = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                           RAD_STR("dtype", "i32")),
                                RAD_NOWEIGHTS),
                      {m.cu_step}, {m.cu_part});
    m.op_cu_add = rw(b, RAD_OP(b, "add",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                          RAD_STR("dtype", "i32")),
                               RAD_NOWEIGHTS),
                     {m.cu_part, m.cu_step}, {m.cu_part});
    if (!m.op_qquant || !m.op_kquant || !m.op_gate_cast ||
        !m.op_kv_store || !m.op_idx_store || !m.op_attn || !m.op_score || !m.op_select ||
        !m.op_cu_fill || !m.op_cu_add0 || !m.op_cu_add)
        return RAD_E_INVAL;

    /* ---- Per-block weights and operations ----------------------------------- */
    m.blocks.resize((size_t)m.n_blocks);
    for (int64_t bi = 0; bi < m.n_blocks; ++bi) {
        Block& bl = m.blocks[(size_t)bi];
        bl.mixer_layer = m.mix_layer[(size_t)bi];
        bl.ffn_layer = m.ffn_layer[(size_t)bi];
        bl.mixer = m.mixer[(size_t)bi];
        bl.ffn = m.ffn[(size_t)bi];
        const int ml = bl.mixer_layer, fl = bl.ffn_layer;
        const RadWeightGroup grp = grp_layer((int)bi);

        /* Wide residual read/write connections. */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.a_norm.weight", (long long)bi),
                              nm.ckpt("layers.%d.attention_norm.weight", ml)));
        bl.a_norm = decl_w(b, nm.f("blk.%lld.a_norm.weight", (long long)bi), RAD_F32, {E},
                           RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        bl.a_read = map_logit_weight(b, nm, (int)bi, "a_read",
                                     nm.ckpt("layers.%d.attention_connection.reader.read_logit", ml));
        bl.a_write = map_logit_weight(b, nm, (int)bi, "a_write",
                                      nm.ckpt("layers.%d.attention_connection.writer.write_logit", ml));
        bl.a_ret = map_logit_weight(b, nm, (int)bi, "a_ret",
                                    nm.ckpt("layers.%d.attention_connection.writer.discount.retention_logit", ml));
        /* The block's ops are declared in the order step() issues them (the builder takes every
         * transient's live range from declaration order): the attention read here, the shortcut
         * read below, then the mixer, the attention write, the FFN read, the FFN and the FFN
         * write. The connections' weights are all declared here, in their old order. */
        bl.op_a_read = wide_read_decl(b, m.streams, bl.a_read, m.mix_read, E, kStreams, T);
        bl.op_a_norm = rmsnorm_decl(b, bl.a_norm, m.mix_read, m.mix_h, E, g.eps, T);
        if (!bl.a_norm || !bl.a_read || !bl.a_write || !bl.a_ret || !bl.op_a_read ||
            !bl.op_a_norm)
            return RAD_E_INVAL;
        if (bl.ffn) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.f_norm.weight", (long long)bi),
                                  nm.ckpt("layers.%d.ffn_norm.weight", fl)));
            bl.f_norm = decl_w(b, nm.f("blk.%lld.f_norm.weight", (long long)bi), RAD_F32, {E},
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            bl.f_read = map_logit_weight(b, nm, (int)bi, "f_read",
                                         nm.ckpt("layers.%d.ffn_connection.reader.read_logit", fl));
            bl.f_write = map_logit_weight(b, nm, (int)bi, "f_write",
                                          nm.ckpt("layers.%d.ffn_connection.writer.write_logit", fl));
            bl.f_ret = map_logit_weight(b, nm, (int)bi, "f_ret",
                                        nm.ckpt("layers.%d.ffn_connection.writer.discount.retention_logit", fl));
            if (!bl.f_norm || !bl.f_read || !bl.f_write || !bl.f_ret) return RAD_E_INVAL;
        }
        if (bl.ffn == 2) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.s_norm.weight", (long long)bi),
                                  nm.ckpt("layers.%d.shortcut_moe_pre_norm.weight", fl)));
            bl.s_norm = decl_w(b, nm.f("blk.%lld.s_norm.weight", (long long)bi), RAD_F32, {E},
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            bl.s_read = map_logit_weight(b, nm, (int)bi, "s_read",
                                         nm.ckpt("layers.%d.shortcut_moe_reader.read_logit", ml));
            bl.op_s_read = wide_read_decl(b, m.streams, bl.s_read, m.short_read, E, kStreams, T);
            bl.op_s_norm = rmsnorm_decl(b, bl.s_norm, m.short_read, m.short_h, E, g.eps, T);
            if (!bl.s_norm || !bl.s_read || !bl.op_s_read || !bl.op_s_norm) return RAD_E_INVAL;
        }

        if (bl.mixer == 0) {
            /* GDP block. */
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)bi, m.kv_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)bi, m.kv_conv));
            const char* lq_in_base = nm.f("blk.%lld.gdp_in", (long long)bi);
            const int lrc = bl.lq_in.declare(
                b, nm, g, lq_in_base, in_l, E, RAD_SHARD_ROW, grp,
                {nm.ckpt("layers.%d.attention.wq.weight", ml),
                 nm.ckpt("layers.%d.attention.wk.weight", ml),
                 nm.ckpt("layers.%d.attention.wv.weight", ml),
                 nm.ckpt("layers.%d.attention.wo_gate.weight", ml)},
                m.act_mix, m.gdp_proj, 0, {q_l, k_l, v_l, gate_l});
            if (lrc != RAD_OK) return lrc;
            const char* ab_name = nm.f("blk.%lld.gdp_ab.weight", (long long)bi);
            RAD_ARCH_TRY(map_concat(b, ab_name,
                                    {nm.ckpt("layers.%d.attention.w_decay.weight", ml),
                                     nm.ckpt("layers.%d.attention.w_beta.weight", ml)}));
            bl.w_ab = decl_w(b, ab_name, RAD_BF16, {ab_l, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                             grp, 0, {Hg, Hg * kGdpU});
            const char* conv_name = nm.f("blk.%lld.gdp_conv.weight", (long long)bi);
            RAD_ARCH_TRY(map_concat(b, conv_name,
                                    {nm.ckpt("layers.%d.attention.q_conv1d.weight", ml),
                                     nm.ckpt("layers.%d.attention.k_conv1d.weight", ml),
                                     nm.ckpt("layers.%d.attention.v_conv1d.weight", ml)}));
            bl.w_conv = decl_w(b, conv_name, RAD_BF16, {conv_l, kGdpConv}, RAD_ACCESS_PER_TOKEN,
                               RAD_SHARD_ROW, grp, 0, {q_l, k_l, v_l});
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.gdp_a_log", (long long)bi),
                                  nm.ckpt("layers.%d.attention.decay.A_log", ml)));
            bl.w_alog = decl_w(b, nm.f("blk.%lld.gdp_a_log", (long long)bi), RAD_F32, {Hg},
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.gdp_dt_bias", (long long)bi),
                                  nm.ckpt("layers.%d.attention.decay.dt_bias", ml)));
            bl.w_dtb = decl_w(b, nm.f("blk.%lld.gdp_dt_bias", (long long)bi), RAD_F32, {Hg},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.gdp_o_norm", (long long)bi),
                                  nm.ckpt("layers.%d.attention.o_norm.weight", ml)));
            bl.w_onorm = decl_w(b, nm.f("blk.%lld.gdp_o_norm", (long long)bi), RAD_F32,
                                {Hg * kGdpHeadV}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.gdp_wo.weight", (long long)bi),
                                  nm.ckpt("layers.%d.attention.wo.weight", ml)));
            bl.w_wo = decl_w(b, nm.f("blk.%lld.gdp_wo.weight", (long long)bi), RAD_BF16,
                             {E, gate_l}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_COL, grp);
            if (!bl.lq_in.op || !bl.w_ab || !bl.w_conv || !bl.w_alog || !bl.w_dtb || !bl.w_onorm ||
                !bl.w_wo)
                return RAD_E_INVAL;
            bl.op_ab = rw(b, RAD_OP(b, "gemm_nt",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", ab_l),
                                               RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(bl.w_ab)),
                          {m.mix_h}, {m.gdp_ab});
            bl.op_conv = rw(b, RAD_OP(b, "ple_conv",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", conv_l),
                                                 RAD_INT("width", kGdpConv), RAD_INT("dilation", 1),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(bl.w_conv)),
                            {m.gdp_proj}, {m.gdp_conv});
            bl.op_prep = rw(b, RAD_OP(b, "gdp_prep",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_k", kGdpHeadK),
                                                 RAD_INT("head_v", kGdpHeadV),
                                                 RAD_INT("num_householder", kGdpU),
                                                 RAD_INT("chunk", 64), RAD_F64("l2_eps", 1e-6),
                                                 RAD_F64("softplus_thr", 20.0)),
                                      RAD_WEIGHTS(bl.w_alog, bl.w_dtb)),
                            {m.gdp_conv, m.gdp_ab}, {m.gdp_qe, m.gdp_ke, m.gdp_ve, m.gdp_g,
                                                     m.gdp_beta});
            bl.op_kkt = rw(b, RAD_OP(b, "gdn_kkt_solve",
                                     RAD_PARAMS(RAD_RANGE("M", 1, 3 * T),
                                                RAD_INT("head_k", kGdpHeadK), RAD_INT("chunk", 64)),
                                     RAD_NOWEIGHTS),
                           {m.gdp_ke, m.gdp_beta, m.gdp_g}, {m.gdp_kkt});
            if (bl.op_kkt) RAD_ARCH_TRY(rad_op_reads(b, bl.op_kkt, &m.gdp_cu3, 1));
            bl.op_scan = rw(b, RAD_OP(b, "gdn_chunk_scan",
                                      RAD_PARAMS(RAD_RANGE("M", 1, 3 * T),
                                                 RAD_INT("head_k", kGdpHeadK),
                                                 RAD_INT("head_v", kGdpHeadV), RAD_INT("chunk", 64),
                                                 RAD_F64("scale", 1.0 / std::sqrt((double)kGdpHeadK))),
                                      RAD_NOWEIGHTS),
                            {m.gdp_qe, m.gdp_ke, m.gdp_ve, m.gdp_kkt, m.gdp_g, m.gdp_beta},
                            {m.gdp_oe});
            if (bl.op_scan) RAD_ARCH_TRY(rad_op_reads(b, bl.op_scan, &m.gdp_cu3, 1));
            bl.op_gnorm_pre = rw(b, RAD_OP(b, "gdp_gated_norm",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", Hg),
                                                      RAD_INT("head_v", kGdpHeadV),
                                                      RAD_INT("num_householder", kGdpU),
                                                      RAD_F64("eps", g.eps)),
                                           RAD_WEIGHTS(bl.w_onorm)),
                                 {m.gdp_oe, m.gdp_proj}, {m.gdp_o});
            /* Under speculation the anchor form (rad_gdp_anchor.h): the core's two copies a
             * sequence hold the committed state and the window's replay records. */
            bl.op_recur = g.max_spec > 0
                ? rw(b, RAD_OP(b, "gdp_recurrent_update",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_k", kGdpHeadK),
                                          RAD_INT("head_v", kGdpHeadV),
                                          RAD_INT("num_householder", kGdpU),
                                          RAD_F64("scale", 1.0 / std::sqrt((double)kGdpHeadK)),
                                          RAD_F64("l2_eps", 1e-6), RAD_F64("softplus_thr", 20.0),
                                          RAD_STR("state_form", "anchor")),
                               RAD_WEIGHTS(bl.w_alog, bl.w_dtb)),
                     {m.gdp_conv, m.gdp_ab}, {m.gdp_od})
                : rw(b, RAD_OP(b, "gdp_recurrent_update",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_k", kGdpHeadK),
                                                  RAD_INT("head_v", kGdpHeadV),
                                                  RAD_INT("num_householder", kGdpU),
                                                  RAD_F64("scale", 1.0 / std::sqrt((double)kGdpHeadK)),
                                                  RAD_F64("l2_eps", 1e-6),
                                                  RAD_F64("softplus_thr", 20.0)),
                                       RAD_WEIGHTS(bl.w_alog, bl.w_dtb)),
                             {m.gdp_conv, m.gdp_ab}, {m.gdp_od});
            bl.op_gnorm_dec = rw(b, RAD_OP(b, "gdp_gated_norm",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", Hg),
                                                      RAD_INT("head_v", kGdpHeadV),
                                                      RAD_INT("num_householder", 1),
                                                      RAD_F64("eps", g.eps)),
                                           RAD_WEIGHTS(bl.w_onorm)),
                                 {m.gdp_od, m.gdp_proj}, {m.gdp_o});
            bl.op_wo = rw(b, RAD_OP(b, "gemm_nt",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", E),
                                               RAD_INT("K", gate_l), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(bl.w_wo)),
                          {m.gdp_o}, {m.delta});
            if (!bl.op_ab || !bl.op_conv || !bl.op_prep || !bl.op_kkt ||
                !bl.op_scan || !bl.op_gnorm_pre || !bl.op_recur || !bl.op_gnorm_dec || !bl.op_wo)
                return RAD_E_INVAL;
        } else {
            /* DSA sparse-MQA block. */
            RAD_ARCH_TRY(declare_dsa(b, m, nm, bl, bi, nm.ckpt("layers.%d", ml)));
        }
        bl.op_a_write = wide_write_decl(b, m.streams, m.delta, bl.a_write, bl.a_ret, E, kStreams,
                                        max_forget, T);
        if (!bl.op_a_write) return RAD_E_INVAL;
        if (bl.ffn) {
            bl.op_f_read = wide_read_decl(b, m.streams, bl.f_read, m.ffn_read, E, kStreams, T);
            bl.op_f_norm = rmsnorm_decl(b, bl.f_norm, m.ffn_read, m.ffn_h, E, g.eps, T);
            if (!bl.op_f_read || !bl.op_f_norm) return RAD_E_INVAL;
        }

        /* Dense FFN, shared expert, or latent shortcut MoE. */
        if (bl.ffn == 1) {
            const int64_t local_ff = kDenseFF / g.world;
            int lrc = bl.lq_dw1.declare(b, nm, g, nm.f("blk.%lld.dense_w1", (long long)bi),
                                        local_ff, E, RAD_SHARD_ROW, grp,
                                        {nm.ckpt("layers.%d.ffn.ffn.w1.weight", fl)},
                                        m.act_ffn, m.mlp_gu);
            if (lrc != RAD_OK) return lrc;
            lrc = bl.lq_dw2.declare(b, nm, g, nm.f("blk.%lld.dense_w2", (long long)bi),
                                    E, local_ff, RAD_SHARD_COL, grp,
                                    {nm.ckpt("layers.%d.ffn.ffn.w2.weight", fl)},
                                    m.act_mlp_dense, m.ffn_delta);
            if (lrc != RAD_OK) return lrc;
            bl.op_dw_act = clamped_relu2_decl(b, m.mlp_gu, m.mlp_act, local_ff, clamp_scale, T);
            if (!bl.lq_dw1.op || !bl.op_dw_act || !bl.lq_dw2.op) return RAD_E_INVAL;
        } else if (bl.ffn == 2) {
            RAD_ARCH_TRY(declare_moe(b, m, nm, bl, bi, nm.ckpt("layers.%d", fl)));
        }
        if (bl.ffn) {
            bl.op_f_write = wide_write_decl(b, m.streams, m.ffn_delta, bl.f_write, bl.f_ret, E,
                                            kStreams, max_forget, T);
            if (!bl.op_f_write) return RAD_E_INVAL;
            /* The MoE's shared expert reads ffn_h after the routed experts (moe_step), which
             * declare_moe declares last: name it here so it stays live over them. */
            RAD_ARCH_TRY(rad_op_reads(b, bl.op_f_write, &m.ffn_h, 1));
        }
    }

    /* The final read port, the model norm, the gather and the head, declared after every block,
     * where step() issues them (the builder takes a transient's live range from declaration
     * order). They used to be declared before the loop, and each block declared its wide-residual
     * writes before its mixer and FFN: `streams`, which the last block's mixer and FFN run beside
     * and the final read takes, was planned dead from the last block's connections on, and a
     * buffer first declared in that block's mixer or FFN could be packed onto it. In a four-block
     * cut ending in a DSA + MoE block, the MoE's expert activations (moe_eff_x) landed on `streams`
     * once the MTP head's declarations moved the packing, and every prompt whose last prefill
     * chunk ran 38 rows or more sampled a different first token (host backend; plain and
     * prompt-lookup serves unaffected). The release's 40 blocks happened to pack clear of it. */
    m.op_final_read = wide_read_decl(b, m.streams, m.readout_logit, m.mix_read, E, kStreams, T);
    m.op_final_norm = rmsnorm_decl(b, m.final_gain, m.mix_read, m.final_hidden, E, g.eps, T);
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     {m.final_hidden}, {m.logit_input});
    m.op_head = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.head)),
                   {m.logit_input}, {m.logits});
    if (!m.op_final_read || !m.op_final_norm || !m.op_gather || !m.op_head) return RAD_E_INVAL;

    /* The MTP draft head after every trunk block, in the order its passes issue it. */
    if (m.want_mtp) RAD_ARCH_TRY(declare_mtp(b, m));

    /* The shared DSA ops are declared once, before any block, but issued inside every DSA block.
     * The builder takes a transient's live range from declaration order (rad_builder.cpp), so the
     * buffers only those shared ops touch looked dead for the whole block loop: the planner could
     * pack them onto bytes a DSA step still needs (mix_h, short_h, the MoE scratch), or onto each
     * other -- dsa_cu_step against dsa_scores, where chunk 0's scores overwrite the step that
     * op_cu_add0 reads next, so every chunked multi-sequence step got wrong sequence bounds.
     * Name them as reads of the last DSA block's last declared op -- its indexer gate, declared
     * after the block's projections and the rest of its indexer (declare_dsa) -- so they stay live
     * across all DSA blocks (ernie55 keeps its score inputs live the same way). The output
     * projection, issued last, is declared before the indexer: anchored there, as before, a model
     * with one DSA block planned dsa_q and the score inputs dead before that block's indexer ops,
     * whose idx_h / idx_k_raw could take their bytes (a four-block cut; the lint flagged it).
     *
     * The list is every buffer a shared DSA op reads or writes. Ten are touched by shared ops only
     * (idx_qq, idx_qs, idx_kq, idx_ks, idx_gate, scores, slots, length, cu_step, cu_part) and would
     * otherwise end before the block loop. Six more are also touched by per-block ops, which
     * already keep them live from the first DSA block to the last, but a shared op reads them
     * later in the step than the last block's own declaration of them -- dsa_q above all, written
     * by wq and read by the attention after the whole indexer -- so they are named too, and every
     * use of every one of them lies inside its planned range whatever the block layout. The
     * seventh such buffer, idx_gate_bf, is the anchor's own output (read next by the shared cast),
     * so it is already live to there and is not named: a read of it by the op that writes it
     * would only be a false read. */
    /*
     * The MTP head (declared just above when the deployment drafts with it) reuses those shared
     * ops in its own DSA block, declared after every trunk block and issued in the draft passes,
     * so its indexer gate is the last DSA one and takes the list: the rule then covers the head's
     * DSA step as it covers the trunk's. The head's MoE also reuses shared ops declared
     * once before the loop -- the latent quantiser (op_quant_lat) and the delta / latent / shared
     * all-reduces -- whose buffers per-block ops touch too; they are named as reads of the head's
     * final add, issued after the head's MoE, so their range covers every issue in a draft pass
     * whatever the declaration order inside the MoE.
     *
     * The head's image scatter needs no entry: it is the head's own op (ImageRows over the head's
     * `embedding`, declared in declare_inputs between the lookup and its reduce, where it is
     * issued), and its rows are raw pass operands (RadBatch::mm_rows/mm_embd, the core's staging
     * for this pass), not the tower's `out` buffer or any buffer a shared op touches. */
    {
        const Block* last_dsa = m.have_mtp ? &m.mtp_blk : nullptr;
        if (!last_dsa)
            for (const Block& bl : m.blocks)
                if (bl.mixer == 1) last_dsa = &bl;
        if (last_dsa)
            RAD_ARCH_TRY(rad_op_reads(b, last_dsa->op_idx_gate,
                                      RAD_BUFS(m.idx_qq, m.idx_qs, m.idx_kq, m.idx_ks, m.idx_gate,
                                               m.scores, m.slots, m.length, m.cu_step, m.cu_part,
                                               m.dsa_q, m.dsa_k, m.dsa_v, m.dsa_o, m.idx_q_raw,
                                               m.idx_k)));
        if (m.have_mtp)
            RAD_ARCH_TRY(rad_op_reads(b, m.mtp.op_final,
                                      RAD_BUFS(m.moe_lat_x, m.moe_lat.q, m.moe_lat.s, m.delta,
                                               m.shared_out)));
    }

    rad_note(b,
             "Mistral 5 Nano (nemochonk): TP%d, %lld blocks, %lld GDP + %lld DSA, %lld MoE + "
             "%lld dense FFNs, %lld wide streams; MXFP4 routed experts, trunk as the container "
             "stores it (BF16 or IQ8R); speculation %d (GDP %s), MTP draft head %s",
             g.world, (long long)m.n_blocks,
             (long long)std::count(m.mixer.begin(), m.mixer.end(), 0),
             (long long)std::count(m.mixer.begin(), m.mixer.end(), 1),
             (long long)std::count(m.ffn.begin(), m.ffn.end(), 2),
             (long long)std::count(m.ffn.begin(), m.ffn.end(), 1), (long long)kStreams,
             g.max_spec, g.max_spec > 0 ? "anchor verify" : "per-candidate",
             m.have_mtp ? "enabled" : "disabled");
    return RAD_OK;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    /* Chained launches: decode is launch-bound (~1,450 kernels a step at TP4). Measured on 4x R9700,
     * TP4, IQ8R trunk, no drafter: single-stream decode 91.0 -> 96.7 tok/s, 8 streams 464 -> 485,
     * prefill unchanged, greedy output and logprobs bit-identical with and without (A/B with
     * RADIANCE_AQL_CHAIN=0). */
    out->chain_pays = RAD_CHAIN_ALWAYS;
    /* A checkpoint with the MTP head (mtp.n_layers 1) reports its draft depth (mtp.depth, 3 in
     * the release), so `num-speculative-tokens: auto` resolves to it; a serial head runs at any
     * depth up to the GDP anchor's window, so it is not fixed. Without the head, `auto` is 0. */
    if (rad_meta_geti(meta, "mtp.n_layers", 0) == 1)
        out->draft_depth = (int)std::min<int64_t>(rad_meta_geti(meta, "mtp.depth", 3),
                                                  rad_gdp_anchor_tmax(kGdpHeadK, kGdpHeadV, kGdpU) - 1);
    /* The tower's rows per output row (the 2 x 2 merge): an encoder pass is whole merged rows. */
    if (PixtralNative::present(meta)) {
        if (rad_meta_geti(meta, "vision_encoder.spatial_merge_size", 0) != 2)
            return RAD_E_UNSUPPORTED;
        out->enc_merge = 4;
    }
    return RAD_OK;
}

static int gdp_step(Model& m, RadCtx* c, const RadBatch* batch, const Block& bl, int64_t bi,
                    int64_t T, int64_t D, int64_t DT, int64_t P, int64_t PT) {
    const Geom& g = m.g;
    const int64_t E = m.E;
    const int64_t Hg = m.local_heads_gdp;
    const int64_t q_l = Hg * kGdpHeadK, k_l = Hg * kGdpU * kGdpHeadK,
                  v_l = Hg * kGdpU * kGdpHeadV, gate_l = Hg * kGdpHeadV;
    const int64_t conv_l = q_l + k_l + v_l, in_l = conv_l + gate_l, ab_l = Hg * (1 + kGdpU);
    const auto* st = kv_batch(batch, m.kv_state);
    const auto* cv = kv_batch(batch, m.kv_conv);
    if (!st || !cv || !st->state_index || !cv->state_index || !batch->cu_seqlens) {
        rad_step_fail(c, "nemochonk: GDP block has no recurrent/convolution state index");
        return RAD_E_STATE;
    }
    const int64_t st_w = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    bl.lq_in.step(c, m.act_mix, m.gdp_proj, T);
    RAD_ISSUE_N(c, bl.op_ab, T, brows(m.mix_h, T), RAD_W(bl.w_ab), brows(m.gdp_ab, T));

    if (D > 0 && DT > 0) {
        const RadOperand cu_d = praw(batch->cu_seqlens, RAD_I32, D + 1);
        const RadOperand nacc = batch->num_accepted ? praw(batch->num_accepted, RAD_I32, D)
                                                    : RAD_NONE;
        RAD_ISSUE_N(c, bl.op_conv, DT,
                    bcol_at(m.gdp_proj, 0, in_l, 0, conv_l, DT), RAD_W(bl.w_conv),
                    kv_cache(m.kv_conv, (int)bi), cu_d, RAD_NONE,
                    praw(cv->state_index, RAD_I32, D), praw(batch->ctx_lens, RAD_I32, D), nacc,
                    bcol_at(m.gdp_conv, 0, conv_l, 0, conv_l, DT));
        RAD_ISSUE_N(c, bl.op_recur, DT,
                    bcol_at(m.gdp_conv, 0, conv_l, 0, conv_l, DT),
                    bcol_at(m.gdp_ab, 0, ab_l, 0, Hg, DT),
                    bcol_at(m.gdp_ab, 0, ab_l, Hg, Hg * kGdpU, DT),
                    RAD_W(bl.w_alog), RAD_W(bl.w_dtb), kv_cache(m.kv_state, (int)bi),
                    praw2(st->state_index, RAD_I32, D, st_w), nacc, cu_d,
                    brows(m.gdp_od, DT));
        RAD_ISSUE_N(c, bl.op_gnorm_dec, DT, brows(m.gdp_od, DT),
                    bcol_at(m.gdp_proj, 0, in_l, conv_l, gate_l, DT), RAD_W(bl.w_onorm),
                    brows(m.gdp_o, DT));
    }
    if (P > 0 && PT > 0) {
        const RadOperand cu_p = praw(batch->cu_seqlens + D, RAD_I32, P + 1);
        RAD_ISSUE_N(c, bl.op_conv, T,
                    bcol_at(m.gdp_proj, 0, in_l, 0, conv_l, T), RAD_W(bl.w_conv),
                    kv_cache(m.kv_conv, (int)bi), cu_p, RAD_NONE,
                    praw(cv->state_index + D, RAD_I32, P),
                    praw(batch->ctx_lens + D, RAD_I32, P), RAD_NONE,
                    bcol_at(m.gdp_conv, 0, conv_l, 0, conv_l, T));
        RAD_ISSUE_N(c, m.op_cu3, P + 1, cu_p, brows(m.gdp_cu3, P + 1));
        RAD_ISSUE_N(c, bl.op_prep, PT,
                    bcol_at(m.gdp_conv, DT, conv_l, 0, conv_l, PT),
                    bcol_at(m.gdp_ab, DT, ab_l, 0, Hg, PT),
                    bcol_at(m.gdp_ab, DT, ab_l, Hg, Hg * kGdpU, PT),
                    RAD_W(bl.w_alog), RAD_W(bl.w_dtb), cu_p,
                    brows(m.gdp_qe, 3 * PT), brows(m.gdp_ke, 3 * PT),
                    brows(m.gdp_ve, 3 * PT), brows(m.gdp_g, 3 * PT),
                    brows(m.gdp_beta, 3 * PT));
        RAD_ISSUE_N(c, bl.op_kkt, 3 * PT, brows(m.gdp_ke, 3 * PT),
                    brows(m.gdp_beta, 3 * PT), brows(m.gdp_g, 3 * PT),
                    brows(m.gdp_cu3, P + 1), brows(m.gdp_kkt, 3 * PT));
        RAD_ISSUE_N(c, bl.op_scan, 3 * PT, brows(m.gdp_qe, 3 * PT),
                    brows(m.gdp_ke, 3 * PT), brows(m.gdp_ve, 3 * PT),
                    brows(m.gdp_kkt, 3 * PT), brows(m.gdp_g, 3 * PT),
                    brows(m.gdp_beta, 3 * PT), kv_cache(m.kv_state, (int)bi),
                    brows(m.gdp_cu3, P + 1), brows(m.gdp_oe, 3 * PT),
                    kv_cache(m.kv_state, (int)bi),
                    praw2(st->state_index + D * st_w, RAD_I32, P, st_w));
        RAD_ISSUE_N(c, bl.op_gnorm_pre, PT, brows(m.gdp_oe, 3 * PT),
                    bcol_at(m.gdp_proj, DT, in_l, conv_l, gate_l, PT), RAD_W(bl.w_onorm),
                    brow_slice(m.gdp_o, DT, PT, gate_l));
    }
    RAD_ISSUE_N(c, bl.op_wo, T, brows(m.gdp_o, T), RAD_W(bl.w_wo), brows(m.delta, T));
    if (g.world > 1) RAD_ISSUE_N(c, m.op_ar_delta, T * E, brows(m.delta, T), RAD_NONE);
    return RAD_OK;
}

static int dsa_step(Model& m, RadCtx* c, const RadBatch* batch, const Block& bl, int64_t bi,
                    int64_t T) {
    const Geom& g = m.g;
    const int64_t E = m.E;
    const auto* lb = kv_batch(batch, m.kv_attn);
    const auto* ib = kv_batch(batch, m.kv_index);
    if (!lb || !ib || !lb->slot_mapping || !ib->slot_mapping || !lb->block_table ||
        !ib->block_table || !batch->positions || !batch->cu_seqlens) {
        rad_step_fail(c, "nemochonk: DSA block missing KV/sequence operands");
        return RAD_E_STATE;
    }
    const int64_t S = batch->n_seq;
    const int64_t live_cols = std::min<int64_t>(m.score_cols, ib->block_table_pitch * kKVBlock);
    if (live_cols <= 0) {
        rad_step_fail(c, "nemochonk: DSA index block table has zero pitch");
        return RAD_E_STATE;
    }

    bl.lq_q.step(c, m.act_mix, m.dsa_q, T);
    bl.lq_k.step(c, m.act_mix, m.dsa_k, T);
    bl.lq_v.step(c, m.act_mix, m.dsa_v, T);
    RAD_ISSUE_N(c, m.op_kv_store, T, brows(m.dsa_k, T), brows(m.dsa_v, T),
                praw(lb->slot_mapping, RAD_I32, T), kv_cache(m.kv_attn, (int)bi));

    /* Indexer. */
    RAD_ISSUE_N(c, bl.op_qn, T, brows(m.mix_h, T), RAD_W(bl.idx_qn_w), RAD_W(bl.idx_qn_b),
                brows(m.idx_h, T));
    RAD_ISSUE_N(c, bl.op_wqb, T, brows(m.idx_h, T), RAD_W(bl.idx_wqb),
                brows(m.idx_q_raw, T));
    RAD_ISSUE_N(c, m.op_qquant, T, brows(m.idx_q_raw, T), brows(m.idx_qq, T),
                brows(m.idx_qs, T));
    RAD_ISSUE_N(c, bl.op_wk_g, T, brows(m.mix_h, T), RAD_W(bl.idx_wk),
                brows(m.idx_k_raw, T));
    RAD_ISSUE_N(c, bl.op_kn, T, brows(m.idx_k_raw, T), RAD_W(bl.idx_kn_w), RAD_W(bl.idx_kn_b),
                brows(m.idx_k, T));
    RAD_ISSUE_N(c, m.op_kquant, T, brows(m.idx_k, T), brows(m.idx_kq, T), brows(m.idx_ks, T));
    RAD_ISSUE_N(c, m.op_idx_store, T, brows(m.idx_kq, T), brows(m.idx_ks, T),
                praw(ib->slot_mapping, RAD_I32, T), kv_cache(m.kv_index, (int)bi));
    RAD_ISSUE_N(c, bl.op_idx_gate, T, brows(m.mix_h, T), RAD_W(bl.idx_wproj),
                brows(m.idx_gate_bf, T));
    RAD_ISSUE_N(c, m.op_gate_cast, T, brows(m.idx_gate_bf, T), brows(m.idx_gate, T));

    const RadOperand bt_idx = praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch);
    const RadOperand bt_att = praw2(lb->block_table, RAD_I32, S, lb->block_table_pitch);
    if (T <= m.score_rows) {
        RAD_ISSUE_N(c, m.op_score, T, brows(m.idx_qq, T), brows(m.idx_qs, T),
                    brows(m.idx_gate, T), kv_cache(m.kv_index, (int)bi), bt_idx,
                    praw(batch->positions, RAD_I32, T), praw(batch->cu_seqlens, RAD_I32, S + 1),
                    bcol_at(m.scores, 0, m.score_cols, 0, live_cols, T));
        RAD_ISSUE_N(c, m.op_select, T, bcol_at(m.scores, 0, m.score_cols, 0, live_cols, T),
                    bt_att, praw(batch->positions, RAD_I32, T),
                    praw(batch->cu_seqlens, RAD_I32, S + 1), brows(m.slots, T),
                    brows(m.length, T));
    } else {
        if (S > 1) RAD_ISSUE_N(c, m.op_cu_fill, 1, brows(m.cu_step, 1));
        for (int64_t r0 = 0; r0 < T; r0 += m.score_rows) {
            const int64_t rn = std::min(m.score_rows, T - r0);
            if (S > 1 && r0 > 0) {
                if (r0 == m.score_rows)
                    RAD_ISSUE_N(c, m.op_cu_add0, S + 1,
                                praw(batch->cu_seqlens, RAD_I32, S + 1), brows(m.cu_step, 1),
                                brows(m.cu_part, S + 1));
                else
                    RAD_ISSUE_N(c, m.op_cu_add, S + 1, brows(m.cu_part, S + 1),
                                brows(m.cu_step, 1), brows(m.cu_part, S + 1));
            }
            const RadOperand cu = (S > 1 && r0 > 0) ? brows(m.cu_part, S + 1)
                                                    : praw(batch->cu_seqlens, RAD_I32, S + 1);
            RAD_ISSUE_N(c, m.op_score, rn, brow_slice(m.idx_qq, r0, rn, kIdxHeads * kIdxDim),
                        brow_slice(m.idx_qs, r0, rn, kIdxHeads),
                        brow_slice(m.idx_gate, r0, rn, kIdxHeads),
                        kv_cache(m.kv_index, (int)bi), bt_idx,
                        praw(batch->positions + r0, RAD_I32, rn), cu,
                        bcol_at(m.scores, 0, m.score_cols, 0, live_cols, rn));
            RAD_ISSUE_N(c, m.op_select, rn,
                        bcol_at(m.scores, 0, m.score_cols, 0, live_cols, rn), bt_att,
                        praw(batch->positions + r0, RAD_I32, rn), cu,
                        brow_slice(m.slots, r0, rn, kTopk), brow_slice(m.length, r0, rn, 1));
        }
    }

    RAD_ISSUE_N(c, m.op_attn, T, brows(m.dsa_q, T), kv_cache(m.kv_attn, (int)bi),
                brows(m.slots, T), brows(m.length, T), brows(m.dsa_o, T));
    bl.lq_o.step(c, m.act_dsa_o, m.delta, T);
    if (g.world > 1) RAD_ISSUE_N(c, m.op_ar_delta, T * E, brows(m.delta, T), RAD_NONE);
    return RAD_OK;
}

static void dense_step(Model& m, RadCtx* c, const Block& bl, int64_t T) {
    const int64_t E = m.E;
    bl.lq_dw1.step(c, m.act_ffn, m.mlp_gu, T);
    RAD_ISSUE_N(c, bl.op_dw_act, T, brows(m.mlp_gu, T), brows(m.mlp_act, T));
    bl.lq_dw2.step(c, m.act_mlp_dense, m.ffn_delta, T);
    if (m.g.world > 1) RAD_ISSUE_N(c, m.op_ar_ffn, T * E, brows(m.ffn_delta, T), RAD_NONE);
}

/* `rows_only`: the routed block over the first T rows rather than the batch's (the MTP head's
 * history pass runs its MoE at the proposal rows only). */
static void moe_step(Model& m, RadCtx* c, const RadBatch* batch, const Block& bl, int64_t T,
                     bool rows_only = false) {
    const int64_t E = m.E;
    bl.lq_moe_down.step(c, m.act_short, m.moe_lat_x, T);
    RAD_ISSUE_N(c, m.op_quant_lat, T, brows(m.moe_lat_x, T), brows(m.moe_lat.q, T),
                brows(m.moe_lat.s, T));
    if (rows_only)
        bl.moe.step_rows(c, T);
    else
        bl.moe.step(c, batch);
    if (m.g.world > 1)
        RAD_ISSUE_N(c, m.op_ar_lat, T * kMoeLatent, brows(m.moe_lat_x, T), RAD_NONE);
    RAD_ISSUE_N(c, bl.op_routed_norm, T, brows(m.moe_lat_x, T), RAD_W(bl.routed_norm_w),
                brows(m.routed_norm, T));
    bl.lq_moe_up.step(c, m.act_routed, m.routed_up, T);
    bl.lq_sw1.step(c, m.act_ffn, m.sh_gu, T);
    RAD_ISSUE_N(c, bl.op_sw_act, T, brows(m.sh_gu, T), brows(m.sh_act, T));
    bl.lq_sw2.step(c, m.act_mlp_shared, m.shared_out, T);
    if (m.g.world > 1)
        RAD_ISSUE_N(c, m.op_ar_shared, T * E, brows(m.shared_out, T), RAD_NONE);
    RAD_ISSUE_N(c, bl.op_join, T, brows(m.routed_up, T), brows(m.shared_out, T),
                brows(m.ffn_delta, T));
}

/* One MTP draft pass (RadBatch::draft_pass, rad_block_nemochonk_mtp.h): a history pass (< 0) over
 * every row of the trunk step, its MoE and head at the proposal rows, or round r > 1 at one row a
 * sequence.
 *
 * A history pass over a prompt chunk with a picture carries its image rows (RadBatch::mm_rows,
 * shifted with the tokens), which the head scatters into its own embedding as the trunk does;
 * drafting is not skipped over image positions (upstream #1394 drafts the same way). A draft
 * pass failure stops the engine, so only what no request produces is refused: an encoder pass
 * (never a draft pass), a tree (the trunk refuses tree verification), no token ids, or image rows
 * the head cannot serve (no tower declared, or counts / data the batch builder never sends). */
static void mtp_pass(Model& m, RadCtx* c, const RadBatch* batch) {
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "nemochonk: no MTP draft head is declared, or a draft round 1 pass (the "
                         "history pass carries round 1)");
        return;
    }
    if (batch->enc || batch->spec_parent || !batch->token_ids) {
        rad_step_fail(c, "nemochonk: an MTP draft pass that is an encoder pass, a tree, or has no "
                         "token ids");
        return;
    }
    if (!m.mtp.images.ok(batch, batch->n_tok)) {
        rad_step_fail(c, "nemochonk: an MTP draft pass's image rows need a declared vision tower "
                         "and row data");
        return;
    }
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    m.mtp.step_inputs(c, batch);
    if (dsa_step(m, c, batch, m.mtp_blk, m.n_blocks, T) < 0) return;
    /* A history pass with no proposal row fills the head's caches and ends there. */
    if (batch->draft_pass < 0 && batch->n_draft_out <= 0) return;
    m.mtp.step_join(c, batch);
    moe_step(m, c, batch, m.mtp_blk, NcMtp::head_rows(batch), true);
    m.mtp.step_head(c, batch);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    Model* mp = models[rad_slot(c)].get();
    if (!mp) {
        rad_step_fail(c, "nemochonk: step before declare");
        return;
    }
    Model& m = *mp;
    if (batch->draft_pass) {
        mtp_pass(m, c, batch);
        return;
    }
    /* A tree verify (rad_drafter_tree) is refused: the core's tree compaction moves recurrent
     * records in the gated-delta-net layout (rad_gdn_anchor.h), not the GDP anchor's. */
    if (batch->enc) {
        if (!m.vision.on) {
            rad_step_fail(c, "nemochonk: an encoder pass, and no vision tower is declared");
            return;
        }
        m.vision.step(c, batch);
        return;
    }
    if (batch->spec_parent) {
        rad_step_fail(c, "nemochonk: tree verification is not declared");
        return;
    }
    if (!m.inject.ok(batch, batch->n_tok)) {
        rad_step_fail(c, "nemochonk: image rows need a declared vision tower and row data");
        return;
    }
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, E = m.E;
    if (T <= 0) return;
    if (!batch->token_ids) {
        rad_step_fail(c, "nemochonk: step has no token ids");
        return;
    }
    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    const int64_t S = batch->n_seq;
    const int64_t P = S - D, PT = T - DT;

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                brows(m.embed_x, T));
    m.inject.step(c, batch, T, E);
    if (g.world > 1)
        RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.embed_x, T), RAD_NONE);
    RAD_ISSUE_N(c, m.op_enter, T, brows(m.embed_x, T), brows(m.streams, T));

    for (int64_t bi = 0; bi < m.n_blocks; ++bi) {
        const Block& bl = m.blocks[(size_t)bi];
        RAD_ISSUE_N(c, bl.op_a_read, T, brows(m.streams, T), RAD_W(bl.a_read),
                    brows(m.mix_read, T));
        RAD_ISSUE_N(c, bl.op_a_norm, T, brows(m.mix_read, T), RAD_W(bl.a_norm),
                    brows(m.mix_h, T));
        if (bl.ffn == 2) {
            RAD_ISSUE_N(c, bl.op_s_read, T, brows(m.streams, T), RAD_W(bl.s_read),
                        brows(m.short_read, T));
            RAD_ISSUE_N(c, bl.op_s_norm, T, brows(m.short_read, T), RAD_W(bl.s_norm),
                        brows(m.short_h, T));
        }
        int rc;
        if (bl.mixer == 0)
            rc = gdp_step(m, c, batch, bl, bi, T, D, DT, P, PT);
        else
            rc = dsa_step(m, c, batch, bl, bi, T);
        if (rc < 0) return;
        RAD_ISSUE_N(c, bl.op_a_write, T, brows(m.streams, T), brows(m.delta, T),
                    RAD_W(bl.a_write), RAD_W(bl.a_ret));
        if (bl.ffn) {
            RAD_ISSUE_N(c, bl.op_f_read, T, brows(m.streams, T), RAD_W(bl.f_read),
                        brows(m.ffn_read, T));
            RAD_ISSUE_N(c, bl.op_f_norm, T, brows(m.ffn_read, T), RAD_W(bl.f_norm),
                        brows(m.ffn_h, T));
            if (bl.ffn == 1)
                dense_step(m, c, bl, T);
            else
                moe_step(m, c, batch, bl, T);
            RAD_ISSUE_N(c, bl.op_f_write, T, brows(m.streams, T), brows(m.ffn_delta, T),
                        RAD_W(bl.f_write), RAD_W(bl.f_ret));
        }
    }
    RAD_ISSUE_N(c, m.op_final_read, T, brows(m.streams, T), RAD_W(m.readout_logit),
                brows(m.mix_read, T));
    RAD_ISSUE_N(c, m.op_final_norm, T, brows(m.mix_read, T), RAD_W(m.final_gain),
                brows(m.final_hidden, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.op_head, batch->n_out, brows(m.logit_input, batch->n_out),
                    RAD_W(m.head), brows(m.logits, batch->n_out));
    }
}

}  // namespace nemochonk

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(nemochonk)
/* Mistral tekken v15 replies (mistral_common 1.13.1): the model opens its own reasoning block,
 * "[THINK]..[/THINK]", then answers and/or calls tools as "[TOOL_CALLS]name[ARGS]{json}", one
 * prefix per call, ended by "</s>". Mistral ships no Jinja template and llama.cpp reads its
 * family with a hand-written handler, so the template analysis cannot derive this; declare it. */
static const char* const kNemochonkCallTriggers[] = { "[TOOL_CALLS]" };
static const RadChatFormat kNemochonkChatFormat = [] {
    RadChatFormat c{};
    c.struct_size         = (uint32_t)sizeof(RadChatFormat);
    c.name                = "plugin:nemochonk";
    c.reasoning_open      = "[THINK]";
    c.reasoning_close     = "[/THINK]";
    c.reasoning_breaks    = kNemochonkCallTriggers;
    c.n_reasoning_breaks  = 1;
    c.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
    c.name_prefix         = "[TOOL_CALLS]";
    c.name_suffix         = "[ARGS]";
    c.call_end            = "";
    c.args_form           = RAD_CHAT_ARGS_OBJECT;
    c.other_value         = RAD_CHAT_VALUE_JSON;
    c.triggers            = kNemochonkCallTriggers;
    c.n_triggers          = 1;
    return c;
}();
namespace nemochonk {
inline const RadChatFormat* chat_format(const RadModelMeta*) { return &kNemochonkChatFormat; }
}
RAD_ARCH_CHAT_FORMAT(nemochonk)
RAD_ARCH_MULTI_INSTANCE()
/* `plugin-options: nemochonk: vision-attention:` -- the Pixtral tower's attention op
 * (rad_block_vision.h, "THE ATTENTION OP"). */
static const char* const kNemochonkVisionAttn[] = { "embed_attn", "attn_dense" };
static const RadOptionSpec kNemochonkOptions[] = {
    { "vision-attention", RAD_OPT_ENUM, "attn_dense", kNemochonkVisionAttn, 2,
      "the vision tower's attention: attn_dense (f32 scores and softmax, as the release's vLLM "
      "reference; the default) or embed_attn (bf16-rounded scores, upstream #1394's)" },
};
extern "C" int rad_plugin_option_count(void) { return 1; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) {
    return i == 0 ? &kNemochonkOptions[0] : nullptr;
}
RAD_ARCH_PLUGIN(nemochonk, "nemochonk", "", "0.1.0",
                "Mistral NemoChonk / Mistral 5 Nano text trunk: wide residual, GDP and DSA "
                "with MXFP4 latent MoE")
#endif
