#!/usr/bin/env python3
"""Convert a Mistral Tekken tokenizer JSON file to a HuggingFace tokenizer.json.

Tekken is a tiktoken-style byte-level BPE tokenizer:

  * vocab entries are ranked 0..N-1 and carry the raw token bytes (base64).  Ranks 0..255
    are the 256 single-byte tokens; every later rank is a merge of two earlier byte strings.
  * Tekken's model token ids are offset by the number of special tokens: special token rank r
    has id r (0..num_special_tokens-1), and regular token rank r has id r + num_special_tokens.
  * The config `pattern` is the pre-tokenization regex (tiktoken `pat_str`).
  * There are no explicit merge pairs in the file: token rank is the merge priority, because
    tiktoken merges the adjacent pair whose concatenated bytes have the lowest rank.

HuggingFace's tokenizer.json BPE model uses the GPT-2 byte-level alphabet for its vocabulary
strings and an explicit, ordered `merges` array.  This converter:

  * maps every regular token's raw bytes to the GPT-2 byte-to-unicode alphabet and places it
    at id rank + num_special_tokens;
  * inserts every special token (with `<SPECIAL_i>` fillers for missing ranks, as
    mistral-common does) into both `added_tokens` and `model.vocab` at id rank;
  * emits a `Split` pre-tokenizer with Tekken's regex (behavior Isolated) followed by
    `ByteLevel(add_prefix_space=false, use_regex=false)`;
  * reconstructs `merges` from the ranked byte vocabulary: for each token in rank order
    (rank >= 256), every split into two tokens present in the vocabulary is emitted as a
    merge pair at that token's rank priority.  All valid splits are included because tiktoken
    only consults the rank of the concatenated pair, so any split can be the adjacent pair
    encountered by the merge loop (for example "   " has two splits into " " + "  " and
    "  " + " ").  Keeping all of them makes the ordered HF merge list reproduce tiktoken's
    lowest-rank-pair choice in every context.
  * uses a ByteLevel decoder so token pieces decode back to raw UTF-8 bytes;
  * adds a TemplateProcessing post-processor that prepends `<s>` (BOS) when special tokens
    are requested.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Dict, List


def bytelevel_table() -> List[str]:
    """GPT-2's bytes_to_unicode table: raw byte 0..255 -> one Unicode character."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = [""] * 256
    for b, c in zip(bs, cs):
        table[b] = chr(c)
    return table


BYTE_TO_CHAR = bytelevel_table()


def bytelevel_encode(raw: bytes) -> str:
    return "".join(BYTE_TO_CHAR[b] for b in raw)


def split_top_level_alternatives(pattern: str) -> List[str]:
    """Split a regex on top-level `|`, ignoring escapes, classes and groups."""
    alts: List[str] = []
    cur: List[str] = []
    depth = 0
    in_class = False
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            cur.append(pattern[i : i + 2])
            i += 2
            continue
        if in_class:
            if c == "]":
                in_class = False
            cur.append(c)
            i += 1
            continue
        if c == "[":
            in_class = True
        elif c == "(":
            depth += 1
        elif c == ")":
            if depth:
                depth -= 1
        elif c == "|" and depth == 0:
            alts.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    alts.append("".join(cur))
    return alts


DIGIT_GROUPS3_ALT = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"


def radiance_compatible_pattern(pattern: str) -> str:
    """Drop the unreachable `\\p{N}{1,2}` alternative next to digit-groups3.

    Radiance's tokenizer_json.cpp recognizes RAD_PRE_DIGIT_GROUPS3 by removing the
    digit-groups3 alternative from a Split pattern and re-cutting the gaps; it requires the
    remaining alternatives not to match digits.  Tekken v15's pattern carries a redundant
    `\\p{N}{1,2}` alternative after digit-groups3.  The digit-groups3 alternative is ordered
    first and matches at any digit-run start (a k-digit prefix with k = len mod 3, or 3 when
    divisible by 3, followed by 3-digit groups), so `\\p{N}{1,2}` is unreachable under
    leftmost-first matching.  Removing it is behaviour-preserving and lets Radiance take its
    exact digit-groups3 path.
    """
    alts = split_top_level_alternatives(pattern)
    if DIGIT_GROUPS3_ALT not in alts:
        return pattern
    kept = [a for a in alts if a != r"\p{N}{1,2}"]
    if len(kept) == len(alts):
        return pattern
    return "|".join(kept)


def write_tokenizer_config(path: Path, specials: Dict[int, str]) -> None:
    """Optional HF tokenizer_config.json sibling carrying BOS/EOS/pad/unk ids.

    Radiance's parse_tokenizer_json reads these spellings from a sibling tokenizer_config.json
    to resolve its bos/eos/pad/unk ids for a TemplateProcessing post-processor; the chat
    template is intentionally not invented here.
    """
    content_to_id = {specials[r]: r for r in range(len(specials))}
    cfg: dict = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "add_bos_token": "<s>" in content_to_id,
        "add_eos_token": False,
    }
    for key, token in (
        ("bos_token", "<s>"),
        ("eos_token", "</s>"),
        ("unk_token", "<unk>"),
        ("pad_token", "<pad>"),
    ):
        if token in content_to_id:
            cfg[key] = token
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def convert(
    tekken_path: Path,
    output_path: Path,
    merge_policy: str = "all",
    tokenizer_config_path: Path | None = None,
) -> dict:
    with tekken_path.open("r", encoding="utf-8") as f:
        doc = json.load(f)

    if "config" not in doc or "vocab" not in doc:
        raise ValueError(f"{tekken_path}: missing config or vocab")

    config = doc["config"]
    original_pattern = config["pattern"]
    pattern = radiance_compatible_pattern(original_pattern)
    if pattern != original_pattern:
        print(
            "note: removed redundant '\\p{N}{1,2}' pre-tokenizer alternative next to the "
            "digit-groups3 rule so Radiance can use RAD_PRE_DIGIT_GROUPS3 exactly",
            file=sys.stderr,
        )
    version = config.get("version", "")

    vocab_size = int(config["default_vocab_size"])
    num_special = int(config.get("default_num_special_tokens", len(doc.get("special_tokens") or [])))
    inner_vocab_size = vocab_size - num_special

    vocab_entries = doc["vocab"]
    if len(vocab_entries) < inner_vocab_size:
        raise ValueError(
            f"vocab has {len(vocab_entries)} entries, need {inner_vocab_size} "
            f"(default_vocab_size {vocab_size} - {num_special} special tokens)"
        )
    # mistral-common's _reload_mergeable_ranks truncates to inner_vocab_size.
    vocab_entries = vocab_entries[:inner_vocab_size]

    # --- special tokens ---------------------------------------------------------------
    specials: Dict[int, str] = {}
    for entry in doc.get("special_tokens") or []:
        rank = int(entry["rank"])
        text = entry["token_str"]
        if not (0 <= rank < num_special):
            raise ValueError(f"special token {text!r} has rank {rank} outside 0..{num_special - 1}")
        if rank in specials:
            raise ValueError(f"duplicate special token rank {rank}")
        specials[rank] = text

    for rank in range(num_special):
        specials.setdefault(rank, f"<SPECIAL_{rank}>")

    if len(set(specials.values())) != num_special:
        raise ValueError("special token strings are not unique")

    # --- regular vocabulary -----------------------------------------------------------
    rank_to_bytes: Dict[int, bytes] = {}
    bytes_to_rank: Dict[bytes, int] = {}
    rank_to_encoded: Dict[int, str] = {}

    for i, entry in enumerate(vocab_entries):
        rank = int(entry["rank"])
        if rank != i:
            raise ValueError(f"vocab entry {i} has rank {rank}; Tekken ranks must be dense")
        raw = base64.b64decode(entry["token_bytes"], validate=True)
        if i < 256 and raw != bytes([i]):
            raise ValueError(f"rank {i} must be single byte {i}, got {raw!r}")
        if raw in bytes_to_rank:
            raise ValueError(f"duplicate token bytes at ranks {bytes_to_rank[raw]} and {i}")
        rank_to_bytes[i] = raw
        bytes_to_rank[raw] = i
        enc = bytelevel_encode(raw)
        assert len(enc) == len(raw), "GPT-2 byte alphabet must map one byte to one character"
        rank_to_encoded[i] = enc

    # --- model vocab: ids 0..num_special-1 special, then regular tokens --------------
    vocab: Dict[str, int] = {}
    for rank in range(num_special):
        text = specials[rank]
        if text in vocab:
            raise ValueError(f"collision between special tokens {text!r}")
        vocab[text] = rank

    for rank in range(inner_vocab_size):
        text = rank_to_encoded[rank]
        token_id = rank + num_special
        if text in vocab:
            raise ValueError(
                f"byte-level text {text!r} of regular token rank {rank} (id {token_id}) "
                f"collides with token id {vocab[text]}"
            )
        vocab[text] = token_id

    # --- merges -----------------------------------------------------------------------
    # tiktoken uses the rank of the concatenated bytes as the pair's merge priority.
    # HF's BPE applies the explicitly listed pairs in list order; placing the pairs of
    # token rank r in rank order gives each token the same priority.
    merges: List[str] = []
    for rank in range(256, inner_vocab_size):
        raw = rank_to_bytes[rank]
        enc = rank_to_encoded[rank]
        splits = [i for i in range(1, len(raw)) if raw[:i] in bytes_to_rank and raw[i:] in bytes_to_rank]
        if not splits:
            raise ValueError(
                f"token rank {rank} ({raw!r}) has no split into two tokens in the vocabulary"
            )
        if merge_policy == "first":
            splits = splits[:1]
        elif merge_policy != "all":
            raise ValueError(f"unknown merge policy {merge_policy!r}")
        for i in splits:
            # One GPT-2 alphabet character per byte, so slicing the encoded string at byte
            # index i is exact.
            merges.append(f"{enc[:i]} {enc[i:]}")

    # --- added tokens ------------------------------------------------------------------
    added_tokens = []
    for rank in range(num_special):
        added_tokens.append(
            {
                "id": rank,
                "content": specials[rank],
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )

    # --- pre-tokenizer / decoder / post-processor -------------------------------------
    pre_tokenizer = {
        "type": "Sequence",
        "pretokenizers": [
            {
                "type": "Split",
                "pattern": {"Regex": pattern},
                "behavior": "Isolated",
                "invert": False,
            },
            {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": False,
            },
        ],
    }

    decoder = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": False,
    }

    unk_token = "<unk>" if "<unk>" in specials.values() else None

    # Mistral's Tekkenizer.encode(..., bos=True, eos=False) prepends <s>; no EOS is added
    # by the tokenizer itself (the chat template / generation config supplies it).
    special_content_to_id = {specials[r]: r for r in range(num_special)}
    if "<s>" in special_content_to_id:
        bos = "<s>"
        bos_id = special_content_to_id[bos]
        post_processor = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": bos, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": bos, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}
            },
        }
    else:
        post_processor = {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {},
        }

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": post_processor,
        "decoder": decoder,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": unk_token,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(tokenizer, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    if tokenizer_config_path is not None:
        write_tokenizer_config(tokenizer_config_path, specials)

    print(
        f"wrote {output_path}: {len(vocab)} tokens "
        f"({num_special} special + {inner_vocab_size} regular), "
        f"{len(merges)} merges, tekken version {version!r}, "
        f"{output_path.stat().st_size / 1e6:.1f} MB",
        file=sys.stderr,
    )
    return tokenizer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path, help="Mistral tekken.json")
    ap.add_argument("output", type=Path, help="output HuggingFace tokenizer.json")
    ap.add_argument(
        "--merge-policy",
        choices=["all", "first"],
        default="all",
        help="emit all token splits as merges (exact tiktoken emulation, default) or one split "
        "per token (smaller file; may diverge)",
    )
    ap.add_argument(
        "--tokenizer-config",
        type=Path,
        default=None,
        help="also write a minimal HuggingFace tokenizer_config.json (BOS/EOS/unk/pad) here; "
        "Radiance reads these ids from this sibling file",
    )
    args = ap.parse_args()
    convert(args.input, args.output, args.merge_policy, args.tokenizer_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
