/* rad_gdp_anchor.h -- the layout of a Gated DeltaProduct state slot under the `anchor` state form
 * of gdp_recurrent_update (docs/OPS.md, `state_form`).
 *
 * Under speculation the core gives a RAD_KV_LINEAR group two copies a sequence and a six-column
 * state_index row (core/mem/kv.cpp, KVGroupPlan::state_copies and state_index_row): columns 0..2
 * name the first copy, 3..5 the second. The per-candidate form (candidate t to column t) would
 * write candidates 0..2 onto one slot, so a rejection would resume from a later candidate's state.
 *
 * The anchor form keeps the committed state, the state before the step's first token, in column
 * 0's slot (the anchor), and one record a token in column 3's slot: the token's whole update. The
 * next step replays its first `num_accepted` records onto the anchor before running its own
 * tokens, so a rejection resumes from the accepted prefix. A fresh slot's records are zero (the
 * core clears both copies when it hands a slot out), and a zero record replays as the identity
 * (decay e^0, beta 0), so a prefill, which writes only the anchor, needs nothing more.
 *
 * Everything is in f32 elements inside one head's [head_v, head_k] block of the record slot, read
 * as a dense row-major block (element p at row p / head_k, column p % head_k):
 *
 *     record t at   t * rec
 *       [0]                                 g, the token's log decay (after any lower bound)
 *       for each Householder step j < U, at 1 + j * (head_k + head_v + 1):
 *         [0, head_k)                       the l2-normalised key k_j
 *         [head_k, head_k + head_v)         the value row v_j
 *         [head_k + head_v]                 beta_j = sigmoid(b_j)
 *
 * This is the record arch/mistrallarge5 (upstream #1394, libref/ref_gdp.cpp `anchor_head`) keeps.
 * A step, or an accepted prefix, longer than `tmax` records is refused: at head_k 128, head_v 64,
 * U 3 a record is 580 floats and a head's block holds 14, so verify windows up to 14 rows
 * (num_speculative_tokens <= 13). Three parties read the layout and must agree: libref
 * (ref_gdn.cpp), libgeneric (gen_gdp.hip) and arch/nemochonk (its max_spec bound). The core's tree
 * compaction (ADV_COMPACT) assumes rad_gdn_anchor.h's layout instead, so a GDP model does not
 * serve tree verification. */
#ifndef RAD_GDP_ANCHOR_H
#define RAD_GDP_ANCHOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Elements of one record. */
static inline int64_t rad_gdp_anchor_rec(int64_t head_k, int64_t head_v, int64_t householder) {
    return 1 + householder * (head_k + head_v + 1);
}

/* Records one head's block holds. */
static inline int64_t rad_gdp_anchor_tmax(int64_t head_k, int64_t head_v, int64_t householder) {
    const int64_t rec = rad_gdp_anchor_rec(head_k, head_v, householder);
    return rec > 0 ? head_v * head_k / rec : 0;
}

/* The anchor's and the records' columns in a state_index row. */
#define RAD_GDP_ANCHOR_COL 0
#define RAD_GDP_RECORD_COL 3

#ifdef __cplusplus
}
#endif
#endif  /* RAD_GDP_ANCHOR_H */
