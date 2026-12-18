/* rad_block_nemochonk_mtp.h -- Mistral 5 Nano's MTP draft head (`mtp_*`, `mtp_layers.0.*`) as a
 * serial drafter (RAD_DRAFT_SERIAL), around one more DSA mixer and latent shortcut MoE that the
 * plugin declares with its own trunk code (declare_dsa, declare_moe) at block index n_blocks (40).
 *
 * Ported from upstream #1394's rad_block_ml5_mtp.h (arch/mistrallarge5, Ml5Mtp). The math is
 * NemotronShortcutMTPLayer around ShortcutMoEAttentionLayer(wide_residual=False) in the vLLM
 * reference (vllm/models/nemotron_shortcut/nvidia/mtp.py, model.py):
 *
 *   h   = the trunk's final hidden, norm(wide readout), at the rows this pass continues from; on
 *         rounds 2..depth the head's own `y` from the round before
 *   e   = embed(the token one position on; the batch builder already shifted token_ids)
 *   x0  = mtp_linear @ concat( RMSNorm(e; mtp_norm_e), RMSNorm(h; mtp_norm_h) )   embedding first
 *   a   = DSA(RMSNorm(x0; attention_norm))              NoPE, its own core and index KV (layer 40)
 *   r1  = x0 + a
 *   U   = routed(RMSNorm(x0; shortcut_moe_pre_norm)) + shared(RMSNorm(r1; ffn_norm))
 *   y   = RMSNorm(U + r1; mtp_norm)          logits = y @ output.weight^T (the trunk's head)
 *
 * One residual stream, no wide residual: the plain read is the identity and the plain write an
 * add, so the routed branch reads the pre-attention residual x0 and the shared branch the
 * post-attention r1 (ShortcutMoELayer.forward). `y` is both the logits input and the next round's
 * `h`. The embedding and the head are the trunk's (the checkpoint has no mtp_* embedding or head).
 *
 * Wired onto the trunk's scratch, which no trunk op uses during a draft pass: the attention's
 * normed input and output (mix_h with its activation pair, delta), the routed and shared inputs
 * (short_h, ffn_h with theirs) and the MoE's output (ffn_delta, routed + shared, op_join). Its
 * own buffers are the gathered or carried hidden (persistent: round r reads round r - 1's), the
 * embedding, the concatenation, x0, r1 and a row scratch.
 *
 * Images: when the trunk declares the Pixtral tower, the head scatters the same image rows into its
 * own embedding (ImageRows, rad_block_vision.h), after its token lookup and before the lookup's
 * exact all-reduce -- the trunk's order. The rows are the pass's own RadBatch::mm_rows/mm_embd:
 * on a history pass the batch builder has already shifted them with the tokens (row j embeds the
 * token at j + 1, and takes the encoder's row when that token is an [IMG]), so the head embeds
 * exactly what the trunk embedded one position on. They are the core's per-pass staging, uploaded
 * with the pass, not the tower's `out` buffer, so nothing the encoder pass wrote has to stay live
 * for a draft pass. A round (> 1) continues past the prompt and carries none. Upstream #1394's
 * Ml5Mtp does the same (w.images, `images`).
 *
 * Passes (RadBatch::draft_pass): a history pass (< 0) runs over every row the trunk step had:
 * every row writes the head's core and index caches, and the MoE, the final norm and the head run
 * on the proposal rows only (draft_out_ids), gathered to the front of x0 and r1 after the
 * attention. A round (> 1) is one row a sequence and runs everything. A history pass with no
 * proposal row ends after the attention (it only fills the caches).
 *
 * Declared in three parts around the plugin's DSA block and MoE, in issue order: `inputs`
 * (gather, embedding, the two input norms, mtp_linear, attention_norm), then the DSA block,
 * `join` (the residual add, the proposal-row selection, ffn_norm and shortcut_moe_pre_norm), the
 * MoE, then `head` (the final add and norm, the logits, the drafter's declaration).
 *
 * Weights stay as the checkpoint holds them: the linears bf16 (mtp_linear is a plain bf16 GEMM;
 * the release's MXFP8 `qscale_weight` sidecars are not read, as for the trunk), the routed experts
 * MXFP4. Their declared names are under the `mtp` scope, so the trunk recipe's `blk.*` rules do
 * not match them. Rounding: every rmsnorm rounds once after its gain, and the adds round to bf16
 * before the norm that reads them (the trunk's choices). */
#ifndef RAD_BLOCK_NEMOCHONK_MTP_H
#define RAD_BLOCK_NEMOCHONK_MTP_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include "rad_block_vision.h"

#include <cstdio>
#include <cstring>
#include <string>

namespace nemochonk {
using namespace rad::arch;

struct NcMtp {
    /* The trunk's buffers and weights the head reads or writes. */
    struct Wire {
        rad_buf    final_hidden = 0, logits = 0;
        rad_buf    attn_in = 0, attn_out = 0;     /* mix_h, delta */
        rad_buf    routed_in = 0, shared_in = 0;  /* short_h, ffn_h */
        rad_buf    moe_out = 0;                   /* ffn_delta */
        rad_weight token = 0, head = 0;
        bool       images = false;   /* the trunk declares the vision tower: image rows merge here too */
    };
    static constexpr const char* kPre = "mtp_layers.0";

    Names   nm{ "mtp" };
    Geom    g{};
    Wire    w{};
    int     layer = 40;
    int64_t E = 3072;
    rad_buf hidden = 0, embedding = 0, concat = 0, x0 = 0, r1 = 0, tmp = 0;
    rad_weight en = 0, hn = 0, eh = 0, an = 0, fn = 0, sn = 0, norm = 0;
    rad_op  op_prev = 0, op_embed = 0, op_embed_ar = 0, op_en = 0, op_hn = 0, op_eh = 0, op_an = 0;
    rad_op  op_resid = 0, op_sel_x = 0, op_back_x = 0, op_sel_r = 0, op_back_r = 0;
    rad_op  op_fn = 0, op_sn = 0, op_final = 0, op_norm = 0, op_head = 0;
    bool    eh_mapped = false;
    ImageRows images{};   /* the image rows scattered into `embedding` (op 0: no tower) */

    /* The scope the head's declared names take: "mtp", under the model's own scope if any. */
    void scope(const char* model_scope) {
        const std::string s = model_scope && *model_scope ? std::string(model_scope) + ".mtp"
                                                          : std::string("mtp");
        nm = Names(s.c_str());
    }

    /* mtp_linear's name map, once: the plugin asks its encoding before declaring anything else of
     * the head (a container converted without the head answers none). */
    int map_eh(RadBuilder* b) {
        if (eh_mapped) return RAD_OK;
        RAD_ARCH_TRY(map_copy(b, nm.f("eh_proj.weight"), nm.ckpt("mtp_linear.weight")));
        eh_mapped = true;
        return RAD_OK;
    }

    /* The head's buffers and weights, and the ops up to the attention's input (`w.attn_in`). */
    int declare_inputs(RadBuilder* b, const Geom& geom, const Wire& wire, int l) {
        g = geom;
        w = wire;
        layer = l;
        E = g.n_embd;
        if (!b || !w.final_hidden || !w.logits || !w.attn_in || !w.attn_out || !w.routed_in ||
            !w.shared_in || !w.moe_out || !w.token || !w.head || g.max_spec < 1)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok;
        hidden = decl_b(b, nm.f("hidden"), RAD_BF16, { T, E }, RAD_BUF_PERSIST);
        embedding = decl_b(b, nm.f("embedding"), RAD_BF16, { T, E });
        concat = decl_b(b, nm.f("concat"), RAD_BF16, { T, 2 * E });
        x0 = decl_b(b, nm.f("x0"), RAD_BF16, { T, E });
        r1 = decl_b(b, nm.f("r1"), RAD_BF16, { T, E });
        tmp = decl_b(b, nm.f("rows"), RAD_BF16, { T, E });
        if (!hidden || !embedding || !concat || !x0 || !r1 || !tmp) return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        auto gain = [&](const char* n, const char* src) -> rad_weight {
            const char* name = nm.f("%s", n);
            if (map_copy(b, name, src) < 0) return 0;
            return decl_w(b, name, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        };
        en = gain("enorm.weight", nm.ckpt("mtp_norm_e.weight"));
        hn = gain("hnorm.weight", nm.ckpt("mtp_norm_h.weight"));
        norm = gain("output_norm.weight", nm.ckpt("mtp_norm.weight"));
        an = gain("attn_norm.weight", nm.ckpt("%s.attention_norm.weight", kPre));
        fn = gain("ffn_norm.weight", nm.ckpt("%s.ffn_norm.weight", kPre));
        sn = gain("route_norm.weight", nm.ckpt("%s.shortcut_moe_pre_norm.weight", kPre));
        RAD_ARCH_TRY(map_eh(b));
        eh = decl_w(b, nm.f("eh_proj.weight"), RAD_BF16, { E, 2 * E }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, grp);
        if (!en || !hn || !norm || !an || !fn || !sn || !eh) return RAD_E_INVAL;

        op_prev = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { w.final_hidden }, { hidden });
        op_embed = rw(b, RAD_OP(b, "embed_lookup",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                           RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                           RAD_INT("vocab_offset", g.vocab_off)),
                                RAD_WEIGHTS(w.token)),
                      {}, { embedding });
        /* The image rows over the [IMG] placeholders' lookups, before the reduce (rank 0 carries
         * them, the others zeros), declared in the order step_inputs issues it. */
        if (w.images) RAD_ARCH_TRY(images.declare(b, T, E, embedding));
        /* Vocab-split lookup: each token's row comes from one rank, so the sum is exact. */
        if (g.world > 1) {
            op_embed_ar = decl_all_reduce_exact(b, g, embedding, E, T, "bf16");
            if (!op_embed_ar) return RAD_E_INVAL;
        }
        op_en = rmsnorm(b, en, embedding, concat);
        op_hn = rmsnorm(b, hn, hidden, concat);
        op_eh = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", E), RAD_INT("K", 2 * E),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(eh)),
                   { concat }, { x0 });
        op_an = rmsnorm(b, an, x0, w.attn_in);
        if (!op_prev || !op_embed || !op_en || !op_hn || !op_eh || !op_an) return RAD_E_INVAL;
        return RAD_OK;
    }

    /* Between the attention (which wrote `w.attn_out`) and the MoE: r1 = x0 + attention; on a
     * history pass the proposal rows of x0 and r1 gathered to the front; the two MoE inputs. */
    int declare_join(RadBuilder* b) {
        const int64_t T = g.max_tok;
        op_resid = add(b, T, x0, w.attn_out, r1);
        op_sel_x = select(b, x0);
        op_back_x = copy(b, tmp, x0);
        op_sel_r = select(b, r1);
        op_back_r = copy(b, tmp, r1);
        op_fn = rmsnorm(b, fn, r1, w.shared_in);
        op_sn = rmsnorm(b, sn, x0, w.routed_in);
        if (!op_resid || !op_sel_x || !op_back_x || !op_sel_r || !op_back_r || !op_fn || !op_sn)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    /* After the MoE (which wrote routed + shared into `w.moe_out`): the final add and norm into
     * the hidden the next round reads, the logits, and the drafter's declaration. */
    int declare_head(RadBuilder* b) {
        const int64_t T = g.max_tok;
        op_final = add(b, T, w.moe_out, r1, tmp);
        op_norm = rmsnorm(b, norm, tmp, hidden);
        op_head = rw(b, RAD_OP(b, "logits_gemm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                          RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w.head)),
                     { hidden }, { w.logits });
        if (!op_final || !op_norm || !op_head) return RAD_E_INVAL;
        RadDrafterDecl dd{};
        dd.name = "mtp";
        dd.kind = RAD_DRAFT_SERIAL;
        dd.depth = (int)g.max_spec;
        dd.mask_token = -1;
        return rad_declare_drafter(b, &dd);
    }

    /* The rows a pass runs its MoE and head on: the proposal rows of a history pass, every row of
     * a draft round. */
    static int64_t head_rows(const RadBatch* batch) {
        return batch->draft_pass < 0 ? batch->n_draft_out : batch->n_tok;
    }

    void step_inputs(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        if (batch->draft_pass < 0 && batch->n_out > 0)
            RAD_ISSUE_N(c, op_prev, batch->n_out, RAD_B(w.final_hidden),
                        praw(batch->out_ids, RAD_I32, batch->n_out), brows(hidden, batch->n_out));
        RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w.token),
                    brows(embedding, T));
        images.step(c, batch, T, E);
        if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * E, brows(embedding, T), RAD_NONE);
        RAD_ISSUE_N(c, op_en, T, brows(embedding, T), RAD_W(en), bcol(concat, 0, E, T));
        RAD_ISSUE_N(c, op_hn, T, brows(hidden, T), RAD_W(hn), bcol(concat, E, E, T));
        RAD_ISSUE_N(c, op_eh, T, brows(concat, T), RAD_W(eh), brows(x0, T));
        RAD_ISSUE_N(c, op_an, T, brows(x0, T), RAD_W(an), brows(w.attn_in, T));
    }
    void step_join(RadCtx* c, const RadBatch* batch) const {
        const int64_t T = batch->n_tok, L = head_rows(batch);
        RAD_ISSUE_N(c, op_resid, T, brows(x0, T), brows(w.attn_out, T), brows(r1, T));
        if (batch->draft_pass < 0) {
            const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, L);
            RAD_ISSUE_N(c, op_sel_x, L, RAD_B(x0), ids, brows(tmp, L));
            RAD_ISSUE_N(c, op_back_x, L, brows(tmp, L), brows(x0, L));
            RAD_ISSUE_N(c, op_sel_r, L, RAD_B(r1), ids, brows(tmp, L));
            RAD_ISSUE_N(c, op_back_r, L, brows(tmp, L), brows(r1, L));
        }
        RAD_ISSUE_N(c, op_fn, L, brows(r1, L), RAD_W(fn), brows(w.shared_in, L));
        RAD_ISSUE_N(c, op_sn, L, brows(x0, L), RAD_W(sn), brows(w.routed_in, L));
    }
    void step_head(RadCtx* c, const RadBatch* batch) const {
        const int64_t L = head_rows(batch);
        RAD_ISSUE_N(c, op_final, L, brows(w.moe_out, L), brows(r1, L), brows(tmp, L));
        RAD_ISSUE_N(c, op_norm, L, brows(tmp, L), RAD_W(norm), brows(hidden, L));
        RAD_ISSUE_N(c, op_head, L, brows(hidden, L), RAD_W(w.head), brows(w.logits, L));
    }

private:
    rad_op rmsnorm(RadBuilder* b, rad_weight gain, rad_buf in, rad_buf o) const {
        return rw(b, RAD_OP(b, "rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", E),
                                       RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(gain)),
                  { in }, { o });
    }
    rad_op add(RadBuilder* b, int64_t rows, rad_buf a, rad_buf c, rad_buf o) const {
        return rw(b, RAD_OP(b, "add",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { a, c }, { o });
    }
    rad_op select(RadBuilder* b, rad_buf src) const {
        return rw(b, RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { tmp });
    }
    rad_op copy(RadBuilder* b, rad_buf src, rad_buf dst) const {
        return rw(b, RAD_OP(b, "cast",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                       RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                            RAD_NOWEIGHTS),
                  { src }, { dst });
    }
};

}  // namespace nemochonk
#endif
