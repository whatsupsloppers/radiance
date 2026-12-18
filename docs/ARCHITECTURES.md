# Supported Architectures

Radiance loads architecture `.so` plugins from `$RADIANCE_HOME/architectures/` (current ABI: **51**). Every plugin is selected by `(arch_id, quant_descriptor)` from the container or checkpoint metadata.

Common rule: legacy 1.x block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers are refused at startup (`linear_retired` in `arch/common/rad_linear.h`). Serve BF16, IQ8R, IQR-V4, EXL3-V3, W4A8 or GGUF containers instead.

---

## Text & Multimodal LLMs

| Plugin | Arch ID(s) | Models & Highlights |
|---|---|---|
| `arch/qwen35_bf16`, `qwen35_fp8` | `qwen35`, `qwen35moe` | Qwen3.5 / 3.8 dense (27B etc.) & Qwen3.5 / 3.6 MoE (35B-A3B), hybrid GDN + full attention, M-RoPE vision/video, DFlash2 / MTP drafter, control vectors (`qwen35_fp8` claims both `fp8_e4m3` and `w8a8_fwht128`) |
| `arch/qwen4exp_fp8` | `qwen4exp`, `qwen4_moe` | Qwen3.8-Flash-Next MoE and Qwen4-35B-A3B (the same architecture at hidden 2048, 40 layers, 256 experts; `model_type: qwen4_moe` maps to `qwen4exp`; QSA on 4-token pages at 4, 6, 8 and 12 queries a KV head, so any of TP1/2/4; see [`docs/QWEN4-35B.md`](QWEN4-35B.md)), QSA sparse attention ([`docs/QSA.md`](QSA.md)), IQR-V4 / W4-W6 / int8 / GGUF experts, PLE n-gram table, vision, DFlash2 / MTP drafter |
| `qwen35_exl3` (out-of-tree) | `qwen35`, `qwen35moe` (`exl3i`) | Qwen3.5 dense & MoE with EXL3-V3 trellis linears (`mad` codebook, `exl3i`, RDNA4), MTP, vision |
| `arch/qwen3vl` | `qwen3vl` | Qwen3-VL dense (e.g. 32B W4A8) with DeepStack vision features & M-RoPE |
| `arch/gemma3` | `gemma3` | Gemma 3 & TranslateGemma 27B (BF16 / IQ8R / W4A8, DFlash2) |
| `arch/gemma4`, `gemma4_bf16` | `gemma4` | Gemma 4 dense (12B/31B) & MoE (26B-A4B), sliding-window + global KV, vision, E2B/E4B audio, IQR/IQ8R-V4, DFlash2 / MTP, control vectors |
| `gemma4_exl3` (out-of-tree) | `gemma4` (`exl3i`) | Gemma 4 dense & MoE with EXL3-V3 trellis linears (`exl3i`, RDNA4), vision/audio, assistant/DFlash drafter |
| `arch/glm5next` | `glm5next` | GLM-5.3-Flash, MLA with int8 or rotated int6 (i6r) latent cache (`plugin/glm`), f16 KDA state, 4 mHC residual streams, vision, native serial MTP |
| `arch/deepseek41` | `deepseek41` | DeepSeek-V4.1-Flash, MLA + sparse sink attention, GGUF / tiered experts, vision, DSpark drafter |
| `arch/ernie55` | `ernie55` | Baidu ERNIE-5.5-Flash-Preview, IQ8R / block-FP8 trunk, MXFP4 or IQR-V4 experts, bf16 or i8 DSA latent cache, TP3 EP, DSpark drafter |
| `arch/gptoss` | `gptoss` | OpenAI GPT-OSS 20B (24L/32E) & 120B (36L/128E), alternating 128-window & full sink GQA 64/8 (`head_dim` 64), YaRN 131K, Harmony reasoning & tools, IQ8R trunk + IQR-V4 experts, TP 1/2/4/8 |
| `arch/bailing_hybrid*` | `bailing_hybrid` | Ling-3.0-flash / tiny (IQ8R + 5 GGUF variants: `iq4_nl`, `q4_K_M`, `q5_K_M`, `q6_K`, `q8_0`), MLA paged prefill |
| `arch/nemotronh` | `nemotronh` | NVIDIA Nemotron-3.5-Bolt-74B-A9B hybrid Mamba/attention/MoE, IQ2_XXS/IQ8R, LiliCorr drafter |
| `arch/nemochonk` | `nemochonk` | Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview: gated DeltaProduct (3 Householder steps) + DSA sparse MQA (4-head FP8 lightning indexer, 256-wide heads), latent MoE with byte-exact MXFP4 experts, 3-stream wide residual, IQ8R trunk, MTP drafter (depth 3), Pixtral vision, TP 1/2/4 |
| `arch/flint` | `flint` | Recursive Flint 39.8B-A2.5B, sink attention + 513 sliding window, IQ8R |
| `arch/inkling2` | `inkling2` | Inkling 2 Mini loop backbone, relative attention (`RADIANCE_REL_COMPACT_MIN`), vision, DFlash2, `hc=1` control vector |
| `arch/museglimmer`, `museglimmer_ct` | `museglimmer` | Meta Muse Glimmer 30B (BF16, W4A8, IQ8R, IQR-V4), windowed ViT + video, DFlash2 |
| `arch/llama_fp8`, `llama_dense_fp8` | `llama`, `nanbeige` | LLaMA-family, MiniCPM5-2B, Nanbeige 4.3 33B & 3B (looped `num_loops=2`, BF16, IQ8R, DSpark / DFlash2 drafters) |
| `arch/laguna` | `laguna` | Poolside Laguna S 2.1 (118B-A8B): 48 hybrid global/SWA layers, per-head softplus gates, sigmoid top-10 over 256 experts plus a shared expert. BF16 with a GPTQ-calibrated IQR-V4 expert recipe and a DFlash drafter |
| `arch/spark25_bf16`, `spark25_w8a8` | `spark25` | Spark X2.6 4B (BF16, IQ8R, thinking + tool calls, DSpark drafter, TP 1/2/3/4/8) |
| `arch/lfm2_bf16`, `lfm3_bf16` | `lfm2`, `lfm3` | LiquidAI LFM2 / LFM2-VL and LFM3-1.7B (BF16 / IQ8R) |
| `arch/hyv3` | `hyv3` | Tencent Hy-Memory-30B-A3B (BF16, W4 GPTQ, GGUF) |
| `arch/hyv4flash` | `hyv4flash` | Tencent Hy4-Flash MoE (BF16 / IQR, Engram, Dragonfly/MLA, vision, DFlash2 / MTP) |
| `arch/raon1mini` | `raon1mini` | KRAFTON Raon-1 mini 30B-A4B sparse MoE (BF16 / MXFP8 import, DFlash2 drafter) |
| `arch/unlimitedocr_bf16` | `unlimitedocr` | Baidu Unlimited-OCR with DeepEncoder vision tower |
| `arch/clef`, `arch/laya` | `clef`, `laya` | Decision / SystemOne models (`/v1/systemone`, `/v1/decisions`); hs-decide-1-flash too, served by the `qwen35` plugins with `--set decision.type=hsdecide` |
| `arch/d1set` | `d1set` | LiquidAI d1-2B (`d1_attention: set`) on the LFM3 trunk (BF16 / IQ8R): the state and up to 16 questions in one pooled pass, the full-attention layers reading d1's set mask (`attn_cross` over gathered keys); noul, choice (and `multiple`), score and number estimates on `/v1/systemone` with the release's calibration. Span reads (text / number / date without a range), boxes and media are refused by name |
| `arch/readout_bf16`, `readout_w8a8` | `readout` | 255-code readout decision models on the Qwen3.5 / 3.8 trunk (BF16 / IQ8R, TP1 or TP2): full attention over the whole prompt, recurrent depth, one prompt a question on the pooled path (templates below) |
| `arch/decider` | `decider` | roudone Decider-4B (JEV pointer head on the Qwen3.5 text trunk, BF16 / IQ8R, TP1): one causal row a question, the head's q/k projections read off the logits row (see below) |

### Decider (JEV pointer head)

[roudone/Decider-4B](https://huggingface.co/roudone/Decider-4B) ships a bare `Qwen3_5TextModel` backbone and a
`pointer_head.safetensors` (q/k Linear 2560 to 256, with bias). Re-key the backbone to `model.language_model.*` with
`model_type qwen3_5`, rename the head to `decider_head.{q,k}.weight` (bf16), and pass its biases and the manifest's
temperature as metadata:

```sh
rad-convert backbone-hf -o decider-iq8r.rad --arch decider --add decider_head.safetensors \
  --set decision.type=decider --set decision.decider.temperature=1.0 \
  --set "decision.decider.q_bias=<256 floats>" --set "decision.decider.k_bias=<256 floats>" \
  --recipe decider-iq8r.recipe \
  --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128
```

`decider-iq8r.recipe` is the `blk.*` lines of `data/recipes/qwen35-readout-iq8r.recipe`.
`/v1/systemone` takes the release's own request and answer form (`core/server/adapters/decider.cpp` ports its
`schema.py` / `model.py` / `server.py`: render, the `<|name|>` escape, limits, 422s); `/healthz` is served for its
clients. Each question is one row (`<|fim_prefix|>` state `<|fim_middle|>` instructions, then
`<|box_start|>` option `<|box_end|>` each, `<|fim_suffix|>`); the first runs alone so the rest reuse the state from the
prefix cache. The plugin keeps final-norm rows in its own paged group and writes `Wq h[decide]` and `Wk h[option_j]`
(f32, 256 columns each) into the logits row as scored candidates (hence the 65536 cap); the server adds the biases and
takes the dot products and softmax in double. Measured on one R9700 against the release's vLLM server, same requests:
4.4x to 7.7x the throughput; against HF transformers, IQ8R flips 23 of 735 verdicts (bf16 18, vLLM 15).
A converted container: [NeuralNotwerk/Decider-4B-Radiance-IQ8R](https://huggingface.co/NeuralNotwerk/Decider-4B-Radiance-IQ8R).

### Decision readout templates

d1-2B: the language model as a plain `lfm3` checkpoint (`model.language_model.*` as `model.*`, `text_config` flattened), then `rad-convert <that> --arch d1set --set decision.type=d1set --set decision.d1set.calibration=<calibration.json> --set decision.d1set.specials=<the added special tokens, a JSON list> --set decision.d1set.codes=2 --set decision.d1set.numbers=1 --set decision.d1set.set_size=16` (IQ8R: add `--recipe data/recipes/lfm3-1.7b-iq8r.recipe`). The prompt strings are the release's, under the LFM Open License v1.0 (`core/server/adapters/LICENSE.lfm`).
d1set's two ops beyond the LFM trunk, `attn_cross` (the set mask) and `lora_expand` (the answer slots' dot products), come from libr4d, libhalo or libcdna where those load, and from libgeneric's `attn_cross_bf16` / `lora_expand_scalar` on every other AMD GPU (libv20 on `gfx906`, libr2d on `gfx103x`, libr3d on `gfx110x`). Those rows have been checked on `gfx1201` with libgeneric loaded ahead of libr4d; Vega 20, RDNA2 and RDNA3 themselves are untested.

`rad-convert <release> --arch readout --set decision.type=readout` (IQ8R: add `--recipe data/recipes/qwen35-readout-iq8r.recipe --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128`) reads `decision_config.json` and adds `readout.safetensors`. `decision.readout.template` picks the release's prompt and answer form (`core/server/adapters/readout_<template>.cpp`): set from GLiDE's `prompt_format` and d3's `format_id` (`d3-code-readout-v1`), else given with `--set decision.readout.template=<template>`.

A readout container's `layer_types` is read as its layer schedule as written, so releases whose full-attention layers do not follow `full_attention_interval` (such as d3-edge) are served. Non-readout Qwen3.5 containers keep the interval check.

| Template | Releases |
|---|---|
| `meteor` | chiranko PKU-KCL-Meteor-v1.5-0.8B / 2B / 4B / 9B / 27B (f32 readout, text only) |
| `d3` | vLLM-SR Decision 3.0 (d3-edge / d3-mini, f32 readout, text only; `format_id` `d3-code-readout-v1`) |
| `glide` | fastino GLiDE-0.8B / 2B; pictures as image parts of the state (27B ships the tower) |
| `adjudex` | newsbang Adjudex (4B v7, 9B v5, 27B v5), up to four pictures in `images`; 0.8B v7 (`attention_mode: block_bidirectional`) is refused at convert |
| `glide` | fastino GLiDE-9B / 27B, with the `midloop` recurrent depth |
| `pplx` | perplexity-ai pplx-decider-flash-v1.3 and pplx-decider-v1.3 (27B) (joint_config protocol 4, separate layout, pictures in `images`; Locate not served; v1.2's protocol 3, every question inline in one sequence, is not) |

## Image, Video, Audio & 3D Generation

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/qwenimage21` | `/v1/images/*` | Qwen-Image 2.1 & 2.1-Turbo (IQ8R, text-to-image and up to 10-ref edits, 2048x2048 default) |
| `arch/qwenimageeditplus` | `/v1/images/edits` | Qwen-Image-Edit-2511 (multi-image instruction editing, Qwen2.5-VL ViT encoder, `flow_euler` renorm) |
| `arch/mossimage` | `/v1/images/*` | MOSS-Image (prompt-to-image, FLUX.2 VAE decoder, BF16 / IQ8R / LoRA) |
| `arch/krea2` | `/v1/images/*` | Krea 2 Raw & Turbo (IQ8R, text-to-image, instruction editing, registered outfill) |
| `arch/flux2` | `/v1/images/*` | FLUX.2 [klein] 4B & 9B, base, distilled & finetunes (BF16 / IQ8R / LoRA, text-to-image and up to 10-ref edits) |
| `arch/flux3` | `/v1/images/*` | FLUX.3 [klein] base & distilled (IQ8R, text-to-image and up to 10-ref edits) |
| `arch/ideogram46` | `/v1/images/*` | Ideogram 4.6 [dev] (BF16 / IQ8R, text-to-image and up to 4-ref edits, logit-normal 12-step schedule, 2048x2048 default) |
| `arch/sdxl` | `/v1/images/*` | Stable Diffusion XL & single-file finetunes (Illustrious, NoobAI, Pony) |
| `arch/anima` | `/v1/images/*` | Anima (BF16) |
| `arch/zimage` | `/v1/images/*` | Z-Image-Turbo & Z-Image (BF16 / IQ8R / LoRA, text-to-image, FLUX.1 VAE decoder, 8-step Turbo default) |
| `arch/esrgan`, `realplksr`, `dat`, `kandinskyimagesr` | `/v1/images/edits` | Image filter upscalers: ESRGAN, RealPLKSR, DAT (BF16) and Kandinsky ImageSR 2.0 (BF16 / IQ8R, multi-scale & creativity levels) |
| `arch/seedvr2` | `/v1/images/edits`, `/v1/videos` | SeedVR2 3B one-step restoration of pictures and clips (BF16 / block FP8) |
| `arch/minimaxh3` | `/v1/videos`, `/v1/images/*` | MiniMax-H3 & FastH3 (int8/W4A8 DiT, stereo audio, optional 2x latent upscaler, ComfyUI node in `integrations/`); MiniMax-H3-Image (int8, text-to-image and up to 16-ref edits, distilled 6-step schedule, 2048x2048 default) |
| `arch/kandinsky6sr` | `/v1/images/edits`, `/v1/videos` | Kandinsky 6.0 Video SR 2.0 distilled (BF16 restoration: two baked PiFlow steps, NABLA attention, clips & stills) |
| `arch/ltx2` | `/v1/videos` | LTX-2.5 base & distilled (IQ8R, video + stereo audio, LoRA support) |
| `arch/wan` | `/v1/videos` | Wan 2.2 TI2V-5B (text-to-video & first-frame I2V, 24 fps MP4, UniPC BH2) |
| `arch/flashvsr` | `/v1/videos`, `/v1/images/edits` | FlashVSR+ turbo (BF16, streaming one-step video super-resolution) |
| `arch/breeze` | `/v1/audio/speech`, WS | Breeze-TTS-2 (BF16, 24 kHz mono, streaming + live `/v1/audio/speech/stream`) |
| `arch/fishomni` | `/v1/audio/speech` | Fish Audio drama-3 (int8, 44.1 kHz mono, speaker tags & voice cloning) |
| `arch/ming3tts` | `/v1/audio/speech` | Ming-3.0-TTS 0.5B (BF16, 44.1 kHz mono, streaming; preset, IP and designed voices, `instructions`, `language`, zero-shot cloning from `references`; long inputs read 24 words a piece) |
| `arch/minimaxmusic3` | `/v1/audio/speech` | MiniMax-Music3 (BF16, 44.1 kHz stereo songs from lyrics + prompt) |
| `arch/hunyuan3d2` | `/generate`, `/send` | Hunyuan3D-2 3D shape generation |

## Embeddings, Rerankers & ASR

| Plugin | API | Models & Highlights |
|---|---|---|
| `arch/embgemma2` | `/v1/embeddings` | EmbeddingGemma 2 (BF16, text/image/video/audio embeddings) |
| `arch/qwen3_embed` | `/v1/embeddings`, `/v1/rerank` | Qwen3-Embedding & Qwen3-Reranker (0.6B, 4B, 8B; BF16 or experimental FFN IQ8R) |
| `arch/nemotron35_embed` | `/v1/embeddings`, `/v1/rerank` | Nemotron-3.5-Embed (1B/8B, text + Pixtral vision) & Rerank 8B |
| `arch/nomicbert` | `/v1/embeddings` | `nomic-embed-text-v2-moe` (BF16) |
| `arch/modernbert` | `/v1/embeddings`, `/classify` | ModernBERT encoders and sequence classifiers (BF16) |
| `arch/qwen3asr_bf16` | `/v1/audio/transcriptions`, `/v1/realtime`, `/v1/audio/align` | Qwen3-ASR 1.7B (BF16, 30 languages, batch & live WebSocket transcription); Qwen3-ForcedAligner-0.6B (word times of a known transcript, 11 languages, clips up to 300 s) |

---

## Per-Model Notes & Traps

### Poolside Laguna S 2.1 (`laguna`)

The plugin declares the BF16 checkpoint and one IQR form: `data/recipes/laguna-s2.1-iq4r-v4.recipe` quantises the 47 routed layers' experts to IQR-V4, leaving the attention trunk, layer 0, the shared expert, embeddings and head at BF16. That is the large win — the experts are most of the 118B — and the first recipe is uncalibrated (no `$CALIB`), so it is a starting point rather than the measured-quality recipe.

```sh
build/bin/rad-convert /srv/models/hf/Laguna-S-2.1 \
  -o laguna-s2.1-iq4r.rad \
  --recipe data/recipes/laguna-s2.1-iq4r-v4.recipe \
  --set quantization_config.quant_method=w8a8 \
  --set quantization_config.fmt=fwht128 \
  --max-ctx 262144
```

The checkpoint's `tokenizer.json` uses `(?:\r?\n)+(?!\r?\n)`, a two-codepoint lookahead Radiance's tokenizer regex does not accept. Replace it with `(?:\r?\n)+(?!\r|\n)` and pass the file with `--tokenizer`; copy `tokenizer_config.json`, `special_tokens_map.json` and `chat_template.jinja` beside it so the BOS/EOS ids and chat template are baked.

The DFlash drafter is bundled with `--draft-model /path/to/Laguna-S-2.1-DFlash` and `--max-spec 7` (the trained block is 16, so 1 anchor + up to 15 drafts; a shorter block is valid). It is BF16 and shares the target's embedding and lm_head.

TP 1/2/4/8 splits query heads, experts and the dense layer-0 FFN; the router stays replicated. A calibrated IQR recipe and IQ8R trunk linears are not declared yet and are refused at declare. The full 1M context is a large KV commitment — at `kv-cache-dtype: i8` it is about 96 GiB — so 128K–262K is the practical starting point on four cards.

### Qwen3-VL (`qwen3vl`)
Convert BF16 checkpoints with `data/recipes/qwen3vl-32b-w4a8.recipe` (`rad-convert <hf_dir> -o qwen3-vl-32b-w4a8.rad --recipe data/recipes/qwen3vl-32b-w4a8.recipe --max-ctx 262144`). Set `mm-max-patches: 0` in YAML for a text-only deployment; no speculative drafter is paired.

### Qwen3-Embedding & Qwen3-Reranker (`qwen3_embed`)
Serve Hugging Face checkpoints directly (`tp: 1`), or quantise FFNs with `data/recipes/qwen3-retrieval-ffn-iq8r-rtn.recipe`. Reference parity scripts live in `tests/gen/qwen3_retrieval_reference.py` and `tests/gen/mkqwen3retrievalgolden.py`.

### Recursive Flint (`flint`)
Convert with `data/recipes/flint-iq8r.recipe`, adding `data/flint-zero-bias.safetensors` (`--add`) and `deploy/chat-templates/flint-chat-template.jinja` (`--chat-template`). Uses sink attention with a 513-token sliding window; serve via `radiance.yaml` (`tp: 2`, `kv-cache-dtype: i8`).

### TranslateGemma 27B (`gemma3`)
Its upstream chat template expects structured language-pair turns and rejects plain health-check turns at startup; set `override-chat-template: deploy/chat-templates/gemma3.jinja` and send formatted prompts to `/v1/completions` if needed.

### DeepSeek-V4.1-Flash (`deepseek41`) & GLM-5.3-Flash (`glm5next`)
- **DeepSeek-V4.1:** Serve with `placement: expert_tiered`, `kv-cache-dtype: fp8`, `ngram-placement: disk`, `expert-profile: data/deepseek41-expert-profile.json`, and `expert-split` on asymmetric PCIe links. For DeepSeek-V4.1-Flash-1214 with vision (`vision-tower-placement: ram`) and native DSpark block speculation (`num-speculative-tokens: 5`, `dspark-walk: "on"`), use `AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark` (uniform `IQ2_XXS` routed experts, `IQ4_NL` DSpark/Engram, BF16/F32 vision tower).
- **GLM-5.3:** Ensure `plugin/glm` is ahead of `libr4d` (`server.kernels: glm,libr4d,libavx,libref`) for fused SwiGLU and int8 MLA kernels. For native serial MTP speculative decoding (`num-speculative-tokens: 3`), use the MTP-enabled container (`AustinM731/glm-5.3-flash-iqr-v4-mtp`, which appends layer 45's 599 `mtp.*` weights to the base IQR-V4 container).

### Krea 2 Instruction Editing & Outfill (`krea2`)
Convert with `--set pipeline.krea_reference_encoder=1 --recipe data/recipes/krea-2-iq8r.recipe`. An edit container keeps its conditioning store resident (`~0.94 GiB` at 1 ref / 1 MP / 8 lanes, up to `6.3 GiB` at 2 refs / 4 MP / 8 lanes; scales linearly with `max-num-seqs`). Send `POST /v1/images/edits` with `images: [...]` (up to `image-gen-max-refs: 2`, optional `ref_boost`; masks are rejected). For Registered Outfill, pass `"outfill": {"horizontal": "center", "vertical": "center"}` (or use `scripts/experiments/krea2_outfill.py`).

### Ideogram 4.6 [dev] (`ideogram46`)
Convert the diffusers pipeline directory with `rad-convert <Ideogram-4.6-dev> --recipe data/recipes/ideogram-4.6-iq8r.recipe -o ideogram-4.6-dev-iq8r.rad` (or `ideogram-4.6-bf16.recipe`); the converter rewrites the pipeline's value orders into the plugin's (`transformer.radiance_layout = 1`), so a container from an older `rad-convert` is refused. It samples 12 Euler steps without guidance on the release's logit-normal schedule (mean `1.25 + 0.25 ln(px / 512^2)`), and references go to `POST /v1/images/edits` (up to 4, each shrunk to 2048x2048 of area and snapped to 32 px). Serves with `tp: 1` or `tp: 2`. The release's magic-prompt LoRA (a prompt rewriter for the text encoder) is not carried.

### Z-Image (`zimage`)
Convert the diffusers pipeline directory with `rad-convert <Z-Image-Turbo> --recipe data/recipes/z-image-turbo-iq8r.recipe -o z-image-turbo-iq8r.rad` (or `z-image-turbo-bf16.recipe`); the release stores its DiT and VAE f32, which an unconverted pipeline is refused for. Turbo samples 8 Euler steps without guidance at 1024x1024 by default. The base Z-Image converts the same way and wants `num_inference_steps: 50` and `true_cfg_scale: 4` in each request. LoRAs in ComfyUI's or diffusers' layout load at runtime (`max-lora-rank: 128` for rank-128 files). Serves with `tp: 1` or `tp: 2`.

### Kandinsky 6.0 Video SR (`kandinsky6sr`)
Convert with `rad-convert <Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers> --recipe data/recipes/kandinsky-6-vsr-bf16.recipe -o kandinsky-6-vsr-2.0-bf16.rad`; the optional latent upscaler is not converted. Serve with `tp: 1`. Pictures are restored in `restoration.tile_side` (512) tiles; a clip's scaled frames must have sides that are multiples of 128 (NABLA's 8x8 latent tiles) and at most that side, and run in windows of up to `restoration.clip_frames` (9) frames. Set either at conversion with `--set`. The K-VAE's temporal `k x 1 x 1` filters run as one GEMM a tap, so they round once a tap where the reference rounds once. NABLA's `vsa_select` and `attn_vsa` rows are in libr4d only, so on other cards startup refuses the model and names those ops.
### Wan 2.2 TI2V-5B (`wan`)
Convert with `rad-convert <Wan2.2-TI2V-5B-Diffusers> --recipe data/recipes/wan-2.2-ti2v-5b-bf16.recipe -o wan-2.2-ti2v-5b-bf16.rad`. Serve with `tp: 1` and `max-num-batched-tokens: 32768`. Emits 24 fps MP4 (`4 * chunks - 3` frames, up to 31 chunks, max 1280x704, sides divisible by 32); pass `input_reference` for first-frame I2V.

### SeedVR2 3B (`seedvr2`)
Convert ComfyUI-SeedVR2's release as shipped: `rad-convert seedvr2_ema_3b_fp8_e4m3fn.safetensors --add ema_vae_fp16.safetensors --add pos_emb.pt --recipe data/recipes/seedvr2-3b-fp8.recipe --set seedvr2.tile_side=1024 --max-tok 4096 -o seedvr2-3b-fp8.rad` (or `seedvr2-3b-bf16.recipe`). `seedvr2.seed` fixes a still's noise. `--set restoration.clip_frames=N` also restores clips of up to N frames, with `--max-tok` at `58 + rows * (1 + (N + 2) / 4)` for `rows = (tile_side / 16)^2`. Serve with `max-num-batched-tokens` at the `--max-tok` it was converted with.

### FlashVSR+ (`flashvsr`)
Put the release's `turbo/dit.safetensors`, `turbo/lq_proj_in.safetensors` and `TCDecoder.ckpt` beside the FlashVSR_plus repository's `prompt_tensor/posi_prompt.pth` in one directory and convert it with `rad-convert <dir> --recipe data/recipes/flashvsr-plus-bf16.recipe -o flashvsr-plus-bf16.rad`. A clip on `/v1/videos` runs in windows of 16 frames, each reading the 5 frames before it and carrying the attention cache and decoder state into the next, so the windows join without cross-fades; frames are padded to multiples of 128 px, up to `flashvsr.tile_side` (1024) a side. A picture on `/v1/images/edits` runs as a one-frame clip a tile at a time.

### EXL3-V3 Plugins (`qwen35_exl3`, `gemma4_exl3`, out-of-tree)
Target RDNA4 (`exl3i`, `^gfx12`) with the `mad` codebook. The EXL3-V3 kernel, quantiser and architecture plugins (`exl3i`, `exl3quant`, `qwen35_exl3`, `gemma4_exl3`) are maintained out of tree and built against an installed radiance prefix (see [`docs/PLUGIN.md`](PLUGIN.md)).

### OpenAI GPT-OSS (`gptoss`)
Upstream releases ship MXFP4 experts at width `2880` (not a multiple of `256` for IQ8R / `128` for IQR-V4). Run `python3 tools/gptoss_prep.py <hf_dir> <out_bf16_dir> --pad 3072` first to dequantise MXFP4, de-interleave `gate_up` into `[gate | up]`, and zero-pad `2880 -> 3072` with exact folded RMSNorm scaling (`w * sqrt(15/16)`, `eps * 15/16`), then convert with `data/recipes/gpt-oss-20b-iq4r-v4.recipe` or `data/recipes/gpt-oss-120b-iq4r-v4.recipe` against recorded Hessians (`CALIB=<dir>`). Serve 20B with `placement: all_vram` (`tp: 1/2/4`, or Strix Halo `libhalo`), and 120B with `tp: 4, placement: all_vram, max-model-len: 131072` on 4× 32 GiB cards (or `placement: expert_tiered` on 1–2 cards).

### Mistral 5 Nano / NemoChonk-Nano (`nemochonk`)
Mistral ships the release in its own consolidated format (`params.json`, `consolidated-*.safetensors`,
`tekken.json`, no `config.json`, no Jinja template). Convert in three steps: the tokenizer, the config the
plugin reads, then the container. The routed experts stay byte-exact OCP MXFP4 (`fp4_e2m1*e8m0[1x32]`);
`data/recipes/nemochonk-iq8r.recipe` makes the trunk's large projections IQ8R (the small ones stay BF16).

```
python arch/nemochonk/tools/tekken_to_tokenizer.py <release>/tekken.json <release>/tokenizer.json \
    --tokenizer-config <release>/tokenizer_config.json
python arch/nemochonk/tools/prep_meta.py <release> <meta>        # --text-only: no vision, no MTP head
rad-convert --config <meta> --recipe data/recipes/nemochonk-iq8r.recipe \
    <release>/consolidated.safetensors.index.json -o nemochonk-iq8r.rad
```

Serve with `override-chat-template: deploy/chat-templates/nemochonk.jinja` (Mistral's tekken v15 format:
`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]{"reasoning_effort": ...}`, `[THINK]` reasoning,
`[TOOL_CALLS]name[ARGS]{...}` calls; text renders are token-identical to `mistral_common`). The model
always reasons; `reasoning_effort` is `low`/`high`/`max` (default `high`), so map client words with
`reasoning-effort-map: "minimal=low,medium=high,xhigh=max"`. Mistral recommends `temperature 1.0`,
`top_p 1.0`, `min_p 0.005`: put them in `<container>.generation.json`.

- **MTP:** `num-speculative-tokens: 2` (depth 3 is in the release; 2 was the faster setting). GDP layers
  verify in `gdp_recurrent_update`'s anchor form (`abi/rad_gdp_anchor.h`). Greedy output is identical
  with and without speculation, text and image prompts alike.
- **Vision:** `mm-max-patches: 12100` (a 1540 x 1540 image) declares the Pixtral tower (needs an FFmpeg
  build). The tower's attention defaults to `attn_dense` (f32 scores, as vLLM's reference);
  `plugin-options: nemochonk: vision-attention: embed_attn` selects #1394's bf16-score form.
- **TP4:** needs the coded four-rank all-reduce fix in `r4d_ar_twoshot_4rank_coded_u4.h` (prefill steps
  over ~170 rows otherwise produce NaN logits).
- **Measured** on 4x Radeon AI PRO R9700 (210 W cap), TP4, IQ8R trunk, MTP 2: prefill 8,355 / 7,585 /
  7,116 tok/s at 2K / 13K / 39K-token prompts (4,577 at 250K); single-stream decode 130-210 tok/s
  depending on how predictable the text is (98 without MTP), 517-622 tok/s across 8 streams.
- **Credits:** the 4-head indexer score / context-scaling select rows, `mqa_attn_sparse` (h256), the
  power-of-two E4M3 indexer quantiser, the Pixtral tower and the `mistral_common` image processor come
  from hazyumps' parallel port in #1394 (`mistrallarge5`); the MTP head and the anchor verify layout
  follow its design, and the elementwise fast paths follow its `r4d_nemochonk_elem_bf16` kernels.
