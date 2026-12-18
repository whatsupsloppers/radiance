#!/usr/bin/env python3
"""Generate Radiance staging config.json + copy tokenizer from the Mistral-native NemoChonk release.

Usage: prep_meta.py SRC_DIR OUT_DIR [--text-only]   (--text-only also leaves the MTP head out)

SRC_DIR holds the release's params.json (and optionally tokenizer.json / tokenizer_config.json made
by tekken_to_tokenizer.py); OUT_DIR receives config.json for `rad-convert --config OUT_DIR`.

Vision: params.json's `vision_encoder` block is copied verbatim under the same name (the core
flattens it to `vision_encoder.*`, booleans as 1/0), which the nemochonk plugin's Pixtral tower
(arch/nemochonk/rad_block_vision.h) and the core's mistral_common image processor read. A
`vision_config` with the tower's patch_size and image_size is added beside it: that is how the core
finds a checkpoint's tower (rad-convert then declares the encoder and writes its weights, BF16 as
stored; the engine sizes the encoder pass). --text-only leaves both out, so the container is the
text trunk alone, as before."""
import json, os, shutil, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = {a for a in sys.argv[1:] if a.startswith("--")}
if flags - {"--text-only"}:
    sys.exit("prep_meta.py: unknown option(s) %s" % " ".join(sorted(flags - {"--text-only"})))
text_only = "--text-only" in flags
if len(args) != 2:
    sys.exit(__doc__)
src = args[0]
out = args[1]
os.makedirs(out, exist_ok=True)
p = json.load(open(os.path.join(src, "params.json")))
pat = p["hybrid_layer_pattern"]
assert len(pat) == p["n_layers"] == 72, (len(pat), p["n_layers"])
# Parse the 72-sublayer pattern into the 40 decoder blocks.
blocks = []
for i, c in enumerate(pat):
    if c in "M*":
        blocks.append(dict(mixer_layer=i, mixer="gdp" if c == "M" else "dsa", ffn=None, ffn_layer=-1))
    else:
        assert blocks
        if c == "-":
            blocks[-1]["ffn"] = "dense"
            blocks[-1]["ffn_layer"] = i
        elif c == "E":
            blocks[-1]["ffn"] = "moe"
            blocks[-1]["ffn_layer"] = blocks[-1]["mixer_layer"]
        else:
            raise ValueError(c)
for b in blocks:
    if b["ffn"] is None:
        b["ffn"] = "none"
assert len(blocks) == 40
# sanity vs params
gdp = p["gdp"]; moe = p["moe"]; wide = p["residual"]["wide_residual"]; dsa = p["dsa"]
cfg = {
    "model_type": "nemochonk",
    "architectures": ["NemoChonkForCausalLM"],
    "hidden_size": p["dim"],
    "num_hidden_layers": len(blocks),
    "num_attention_heads": p["n_heads"],
    "num_key_value_heads": p["n_kv_heads"],
    "head_dim": p["head_dim"],
    "intermediate_size": 12288,
    "moe_intermediate_size": moe["expert_hidden_dim"],
    "vocab_size": p["vocab_size"],
    "max_position_embeddings": p["max_position_embeddings"],
    "rms_norm_eps": p["norm_eps"],
    "rope_theta": p["rope_theta"],
    "num_experts": moe["num_experts"],
    "num_experts_per_tok": moe["num_experts_per_tok"],
    "n_shared_experts": moe["num_shared_experts"],
    "tie_word_embeddings": bool(p.get("tied_embeddings", False)),
    "quantization_config": {"quant_method": "mxfp4"},
    "nemochonk": {
        "mixer_layers": [b["mixer_layer"] for b in blocks],
        "mixer_types": [b["mixer"] for b in blocks],
        "ffn_types": [b["ffn"] for b in blocks],
        "ffn_layers": [b["ffn_layer"] for b in blocks],
        "wide_streams": wide["num_residuals"],
        "wide_max_forget": wide["retention"]["max_forget"],
        "gdp_heads": gdp["n_qk_heads"],
        "gdp_v_heads": gdp["n_v_heads"],
        "gdp_head_k": gdp["qk_head_dim"],
        "gdp_head_v": gdp["v_head_dim"],
        "gdp_householder": gdp["num_householder"],
        "gdp_conv_width": gdp["conv_kernel_size"],
        "attn_heads": p["n_heads"],
        "attn_kv_heads": p["n_kv_heads"],
        "attn_head_dim": p["head_dim"],
        "attn_topk": dsa["topk"],
        "index_heads": dsa["n_heads"],
        "index_heads_padded": 16,
        "index_head_dim": dsa["head_dim"],
        "index_norm_eps": dsa["norm_eps"],
        "moe_latent": moe["expert_latent_dim"],
        "moe_shared_width": moe["expert_hidden_dim"] * moe["num_shared_experts"],
        "moe_clamp": p["squared_relu_tanh_clamp_scale"],
        "moe_route_scale": moe["routed_scale"],
        "dense_width": p["hidden_dim"],
    },
}
# Pixtral vision tower: params.json's block as is, plus the vision_config pair the core keys on.
ve = p.get("vision_encoder")
if ve and not text_only:
    need = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
            "patch_size", "image_size", "num_channels", "rope_theta", "spatial_merge_size",
            "mm_projector_id", "image_token_id", "image_break_token_id", "image_end_token_id")
    missing = [k for k in need if k not in ve]
    assert not missing, ("vision_encoder lacks", missing)
    cfg["vision_encoder"] = dict(ve)
    cfg["vision_config"] = {"patch_size": ve["patch_size"], "image_size": ve["image_size"]}
# Radiance flatten_json turns lists of scalars into space-separated strings.
# The MTP draft head (params.json `mtp`), read by arch/nemochonk's check_mtp and probe:
# mtp.n_layers / mtp.depth drive `num-speculative-tokens: auto` (the probe's draft depth) and
# the head's declaration; the rest is checked against the one head the plugin serves. Nulls are
# dropped here as Radiance's flatten_json drops them; booleans flatten to 1/0.
mtp = p.get("mtp")
if mtp and mtp.get("n_layers") and not text_only:
    def keep(d):
        return {k: (keep(v) if isinstance(v, dict) else v) for k, v in d.items() if v is not None}
    cfg["mtp"] = keep(mtp)
    assert cfg["mtp"]["n_layers"] == 1 and cfg["mtp"]["depth"] >= 1, cfg["mtp"]

json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
for f in ("tokenizer.json", "tokenizer_config.json"):
    s = os.path.join(src, f)
    if os.path.exists(s):
        shutil.copy2(s, os.path.join(out, f))
print("wrote", out)
print(json.dumps({k: (v if k != "nemochonk" else {x: y for x, y in v.items() if x not in ("mixer_layers","mixer_types","ffn_types","ffn_layers")}) for k, v in cfg.items()}, indent=2))
print("blocks:")
for i,b in enumerate(blocks): print(i, b)
