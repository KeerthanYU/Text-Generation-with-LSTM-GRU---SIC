"""Memory-efficient multi-domain dataset loader and vocabulary expander.

Builds a balanced character-level corpus combining:
1. Category A (Literary / Creative): sarnab/Shakespeare_Corpus (MIT)
2. Category B (General Modern English): Salesforce/wikitext-2-raw-v1 (CC BY-SA 3.0 / GFDL)
   and roneneldan/TinyStories (CDLA-Sharing-1.0)
3. Category C (Conversational AI): OpenAssistant/oasst1 (Apache 2.0)

Original processed artifacts (`data/processed/*`) are never modified. The expanded
vocabulary guarantees exact index preservation for original character IDs 0..64.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any
import unicodedata

import numpy as np
from numpy.lib.format import open_memmap


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIG_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ORIG_CHAR_TO_ID_PATH = ORIG_DATA_DIR / "char_to_id.json"

ENHANCED_DATA_DIR = PROJECT_ROOT / "data" / "processed_enhanced"
ENHANCED_CHAR_TO_ID_PATH = ENHANCED_DATA_DIR / "char_to_id.json"
ENHANCED_ID_TO_CHAR_PATH = ENHANCED_DATA_DIR / "id_to_char.json"
ENHANCED_MANIFEST_PATH = ENHANCED_DATA_DIR / "dataset_manifest.json"

ENHANCED_SEQUENCE_LENGTH = 160
ENHANCED_DEFAULT_STRIDE = 2
DATA_TYPE = np.int32
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

USER_PREFIX = "USER:"
ASSISTANT_PREFIX = "ASSISTANT:"

# Verified Hugging Face licenses and redistribution/attribution notes.
DATASET_SOURCES_METADATA: dict[str, dict[str, str]] = {
    "shakespeare": {
        "hf_id": "sarnab/Shakespeare_Corpus",
        "config": "default",
        "category": "A: Literary / Creative",
        "license": "MIT",
        "usage_notes": (
            "Hugging Face repository lists MIT license. Preserved for literary "
            "and creative cadence alongside original baseline compatibility."
        ),
    },
    "wikitext2": {
        "hf_id": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "category": "B: General Modern English (Encyclopedic)",
        "license": "CC BY-SA 3.0 / GFDL",
        "usage_notes": (
            "Derived from Wikipedia; requires attribution and ShareAlike compliance "
            "if transformed dataset derivatives are redistributed."
        ),
    },
    "tinystories": {
        "hf_id": "roneneldan/TinyStories",
        "config": "default",
        "category": "B: General Modern English (Narrative)",
        "license": "CDLA-Sharing-1.0",
        "usage_notes": (
            "Permits computational use (model training) and sharing; modified or "
            "published Enhanced Data must carry CDLA-Sharing-1.0."
        ),
    },
    "oasst1": {
        "hf_id": "OpenAssistant/oasst1",
        "config": "default",
        "category": "C: Conversational Dialogue",
        "license": "Apache-2.0",
        "usage_notes": (
            "Permits research, modification, and commercial use with copyright "
            "and Apache-2.0 notice retention."
        ),
    },
}

DEFAULT_CHAR_BUDGETS: dict[str, int] = {
    "shakespeare": 440_000,
    "wikitext2": 440_000,
    "tinystories": 440_000,
    "oasst1": 880_000,
}

_PUNCT_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\r\n", "\n"),
    ("\r", "\n"),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u02bc", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u201e", '"'),
    ("\u2013", "-"),
    ("\u2014", "-"),
    ("\u2212", "-"),
    ("\u2026", "..."),
    ("\u00a0", " "),
    ("\t", " "),
)

_PRINTABLE_ASCII_AND_NL = frozenset(["\n", *(chr(i) for i in range(32, 127))])
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ ]{2,}")
_WIKI_SPACE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_WIKI_PAREN_OPEN_RE = re.compile(r"\(\s+")
_WIKI_PAREN_CLOSE_RE = re.compile(r"\s+\)")
_WIKI_QUOTE_RE = re.compile(r"\s+'\s+")


def normalize_to_clean_ascii(text: str, *, max_non_ascii_ratio: float = 0.03) -> str | None:
    """Normalize typographic Unicode/accents to clean ASCII; reject noisy non-English rows."""
    if not text or not isinstance(text, str):
        return None

    cleaned = text
    for src_ch, dst_ch in _PUNCT_REPLACEMENTS:
        cleaned = cleaned.replace(src_ch, dst_ch)

    # Fold compatibility/combining accents (e.g., e + acute -> e).
    nfkd = unicodedata.normalize("NFKD", cleaned)
    ascii_chars: list[str] = []
    disallowed_count = 0
    total_non_ws = 0
    for ch in nfkd:
        if unicodedata.combining(ch):
            continue
        if not ch.isspace():
            total_non_ws += 1
        if ch in _PRINTABLE_ASCII_AND_NL:
            ascii_chars.append(ch)
        else:
            disallowed_count += 1

    if total_non_ws == 0:
        return None
    if disallowed_count / max(total_non_ws, 1) > max_non_ascii_ratio:
        return None

    joined = "".join(ascii_chars)
    joined = "\n".join(line.rstrip() for line in joined.split("\n"))
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    joined = _MULTI_SPACE_RE.sub(" ", joined).strip()
    return joined or None


def _tidy_wikitext_line(line: str) -> str:
    """Reduce tokenized-style spacing artifacts present in WikiText-2 raw prose."""
    out = _WIKI_SPACE_PUNCT_RE.sub(r"\1", line)
    out = _WIKI_PAREN_OPEN_RE.sub("(", out)
    out = _WIKI_PAREN_CLOSE_RE.sub(")", out)
    out = _WIKI_QUOTE_RE.sub("' ", out)
    out = out.replace(" 's ", "'s ").replace(" n't ", "n't ")
    return out.strip()


def load_original_vocab(char_to_id_path: Path = ORIG_CHAR_TO_ID_PATH) -> dict[str, int]:
    """Load the immutable 65-character original vocabulary and verify contiguous IDs 0..64."""
    with open(char_to_id_path, "r", encoding="utf-8") as fh:
        orig_c2i = json.load(fh)
    orig_c2i = {str(k): int(v) for k, v in orig_c2i.items()}
    if len(orig_c2i) != 65 or set(orig_c2i.values()) != set(range(65)):
        raise ValueError(
            f"Expected 65 contiguous IDs 0..64 in {char_to_id_path}, got {len(orig_c2i)} entries."
        )
    return orig_c2i


def build_expanded_vocabulary(
    texts: list[str],
    base_char_to_id: dict[str, int],
) -> tuple[dict[str, int], dict[int, str]]:
    """Build expanded char_to_id/id_to_char preserving original IDs 0..64 verbatim."""
    if not texts:
        raise ValueError("Cannot build expanded vocabulary from an empty corpus.")

    observed_chars: set[str] = set()
    for block in texts:
        observed_chars.update(block)

    # Filter strictly to safe printable ASCII + newline while preserving all 65 baseline tokens.
    observed_safe = {ch for ch in observed_chars if ch in _PRINTABLE_ASCII_AND_NL}
    new_chars = sorted(ch for ch in observed_safe if ch not in base_char_to_id)

    char_to_id: dict[str, int] = {}
    for ch, idx in sorted(base_char_to_id.items(), key=lambda kv: kv[1]):
        char_to_id[ch] = idx

    next_id = len(base_char_to_id)
    for ch in new_chars:
        char_to_id[ch] = next_id
        next_id += 1

    id_to_char = {idx: ch for ch, idx in char_to_id.items()}
    return char_to_id, id_to_char


def _sample_records_to_budget(
    records: list[str],
    char_budget: int,
    seed: int,
    separator: str = "\n\n",
) -> tuple[list[str], int]:
    """Deterministically deduplicate and collect clean records up to char_budget."""
    seen_hashes: set[bytes] = set()
    unique_records: list[str] = []
    for rec in records:
        digest = hashlib.blake2b(rec.encode("utf-8"), digest_size=16).digest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        unique_records.append(rec)

    rng = random.Random(seed)
    rng.shuffle(unique_records)

    selected: list[str] = []
    total_chars = 0
    sep_len = len(separator)
    for rec in unique_records:
        added = len(rec) + (sep_len if selected else 0)
        if selected and total_chars + added > char_budget:
            break
        selected.append(rec)
        total_chars += added
    return selected, total_chars


def _collect_shakespeare_records(char_budget: int, seed: int) -> list[str]:
    """Load Shakespeare records and group into multi-line literary passages."""
    from datasets import load_dataset

    ds = load_dataset("sarnab/Shakespeare_Corpus", split="train")
    raw_lines: list[str] = []
    for row in ds:
        txt = normalize_to_clean_ascii(str(row.get("text") or ""), max_non_ascii_ratio=0.05)
        if txt:
            raw_lines.append(txt)

    # Group every 8 consecutive lines into a coherent scene/speech block before splitting 80:10:10.
    blocks = [
        "\n".join(raw_lines[i : i + 8])
        for i in range(0, len(raw_lines), 8)
        if raw_lines[i : i + 8]
    ]
    selected, _ = _sample_records_to_budget(blocks, char_budget=char_budget, seed=seed, separator="\n\n")
    return selected


def _collect_wikitext2_records(char_budget: int, seed: int) -> list[str]:
    """Load WikiText-2 raw prose paragraphs, excluding section headings and symbol clutter."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    paragraphs: list[str] = []
    for row in ds:
        raw = str(row.get("text") or "").strip()
        if not raw or raw.startswith("=") or len(raw) < 80:
            continue
        if _URL_RE.search(raw):
            continue
        cleaned = normalize_to_clean_ascii(raw, max_non_ascii_ratio=0.02)
        if not cleaned or len(cleaned) < 80:
            continue
        tidied = _tidy_wikitext_line(cleaned)
        if tidied:
            paragraphs.append(tidied)

    selected, _ = _sample_records_to_budget(paragraphs, char_budget=char_budget, seed=seed + 1, separator="\n\n")
    return selected


def _collect_tinystories_records(char_budget: int, seed: int) -> list[str]:
    """Stream a reproducible slice of concise modern English narratives from TinyStories."""
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    candidates: list[str] = []
    # Stream ~3x target candidate pool cleanly without downloading the full multi-GB dataset.
    max_candidates = max(1_500, (char_budget // 250) + 500)
    for row in ds:
        cleaned = normalize_to_clean_ascii(str(row.get("text") or ""), max_non_ascii_ratio=0.01)
        if cleaned and 150 <= len(cleaned) <= 1_400:
            candidates.append(cleaned)
        if len(candidates) >= max_candidates:
            break

    selected, _ = _sample_records_to_budget(candidates, char_budget=char_budget, seed=seed + 2, separator="\n\n")
    return selected


def _collect_oasst1_conversations(char_budget: int, seed: int) -> list[str]:
    """Reconstruct concise English multi-turn USER:/ASSISTANT: threads from OpenAssistant/oasst1."""
    from datasets import load_dataset

    ds = load_dataset("OpenAssistant/oasst1", split="train+validation")
    trees: dict[str, dict[str, dict[str, Any]]] = {}
    children_map: dict[str, dict[str | None, list[dict[str, Any]]]] = {}

    for row in ds:
        if row.get("lang") != "en" or row.get("deleted") or row.get("review_result") is False:
            continue
        tree_id = row.get("message_tree_id")
        msg_id = row.get("message_id")
        if not tree_id or not msg_id:
            continue
        trees.setdefault(tree_id, {})[msg_id] = row
        children_map.setdefault(tree_id, {}).setdefault(row.get("parent_id"), []).append(row)

    dialogues: list[str] = []
    for tree_id in sorted(trees.keys()):
        tree_children = children_map[tree_id]
        roots = tree_children.get(None, [])
        if not roots:
            continue
        cur: dict[str, Any] | None = roots[0]
        turns: list[str] = []
        valid_tree = True

        for _step in range(6):  # Up to 3 USER + 3 ASSISTANT turns cleanly.
            if cur is None:
                break
            role = cur.get("role")
            raw_text = str(cur.get("text") or "")
            # Exclude heavy code fences or long URL dumps unsuited for a 128-unit char RNN.
            if "```" in raw_text or _URL_RE.search(raw_text):
                if not turns:
                    valid_tree = False
                break
            cleaned = normalize_to_clean_ascii(raw_text, max_non_ascii_ratio=0.02)
            max_turn_chars = 280 if role == "prompter" else 750
            if not cleaned or len(cleaned) > max_turn_chars:
                if not turns:
                    valid_tree = False
                break

            # Collapse multi-line answers slightly so turn structure stays crisp inside 160 chars.
            single_para = _MULTI_NEWLINE_RE.sub("\n", cleaned)
            prefix = USER_PREFIX if role == "prompter" else ASSISTANT_PREFIX
            turns.append(f"{prefix} {single_para}")

            kids = tree_children.get(cur["message_id"], [])
            if not kids:
                cur = None
                break
            kids_sorted = sorted(
                kids,
                key=lambda r: (
                    r.get("rank") if r.get("rank") is not None else 9999,
                    r.get("message_id", ""),
                ),
            )
            cur = kids_sorted[0]

        if not valid_tree or len(turns) < 2:
            continue
        # Ensure dialogue ends with an ASSISTANT turn, never a dangling USER prompt.
        if turns[-1].startswith(USER_PREFIX):
            turns.pop()
        if len(turns) < 2:
            continue

        conv_text = "\n".join(turns)
        if 40 <= len(conv_text) <= 1_800:
            dialogues.append(conv_text)

    selected, _ = _sample_records_to_budget(dialogues, char_budget=char_budget, seed=seed + 3, separator="\n\n")
    return selected


def split_records_80_10_10(
    records: list[str],
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Split a source's records 80:10:10 before sequence windowing to avoid cross-split leakage."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    if n < 10:
        raise ValueError(f"Expected at least 10 records to split 80:10:10, got {n}.")
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + max(1, int(n * VAL_RATIO))
    val_end = min(val_end, n - 1)
    return shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]


def encode_split_text(text: str, char_to_id: dict[str, int]) -> np.ndarray:
    """Encode cleaned text string to contiguous np.int32 token IDs."""
    return np.fromiter((char_to_id[ch] for ch in text), dtype=DATA_TYPE, count=len(text))


def write_sequence_memmaps(
    encoded: np.ndarray,
    x_path: Path,
    y_path: Path,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
    stride: int = ENHANCED_DEFAULT_STRIDE,
    chunk_size: int = 25_000,
) -> dict[str, Any]:
    """Stream sliding input/target windows directly to disk-backed .npy memmaps."""
    n_chars = int(len(encoded))
    num_sequences = (n_chars - 1 - sequence_length) // stride + 1
    if num_sequences <= 0:
        raise ValueError(
            f"Encoded length ({n_chars}) too short for sequence_length={sequence_length}."
        )

    x_path.parent.mkdir(parents=True, exist_ok=True)
    x_mm = open_memmap(str(x_path), mode="w+", dtype=DATA_TYPE, shape=(num_sequences, sequence_length))
    y_mm = open_memmap(str(y_path), mode="w+", dtype=DATA_TYPE, shape=(num_sequences, sequence_length))

    offsets = np.arange(sequence_length, dtype=np.int64)
    for start in range(0, num_sequences, chunk_size):
        end = min(start + chunk_size, num_sequences)
        starts = (np.arange(start, end, dtype=np.int64) * stride)[:, None]
        x_idx = starts + offsets[None, :]
        x_mm[start:end] = encoded[x_idx]
        y_mm[start:end] = encoded[x_idx + 1]

    x_mm.flush()
    y_mm.flush()
    del x_mm, y_mm
    return {"num_sequences": int(num_sequences), "sequence_length": int(sequence_length), "stride": int(stride)}


def prepare_enhanced_dataset(
    *,
    char_budgets: dict[str, int] | None = None,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
    train_stride: int = ENHANCED_DEFAULT_STRIDE,
    eval_stride: int = 1,
    output_dir: Path = ENHANCED_DATA_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Collect multi-domain datasets, build expanded vocab (preserving 0..64), and write splits."""
    budgets = dict(DEFAULT_CHAR_BUDGETS)
    if char_budgets:
        budgets.update(char_budgets)

    collectors = {
        "shakespeare": lambda: _collect_shakespeare_records(budgets["shakespeare"], seed),
        "wikitext2": lambda: _collect_wikitext2_records(budgets["wikitext2"], seed),
        "tinystories": lambda: _collect_tinystories_records(budgets["tinystories"], seed),
        "oasst1": lambda: _collect_oasst1_conversations(budgets["oasst1"], seed),
    }

    split_buckets: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    source_stats: dict[str, dict[str, Any]] = {}
    all_records_for_vocab: list[str] = []

    for idx, (source_key, collector) in enumerate(collectors.items()):
        records = collector()
        tr_recs, va_recs, te_recs = split_records_80_10_10(records, seed=seed + idx * 17)
        split_buckets["train"].extend(tr_recs)
        split_buckets["val"].extend(va_recs)
        split_buckets["test"].extend(te_recs)
        all_records_for_vocab.extend(records)

        tr_chars = sum(len(r) for r in tr_recs)
        va_chars = sum(len(r) for r in va_recs)
        te_chars = sum(len(r) for r in te_recs)
        source_stats[source_key] = {
            **DATASET_SOURCES_METADATA[source_key],
            "records_total": len(records),
            "records_split": {"train": len(tr_recs), "val": len(va_recs), "test": len(te_recs)},
            "chars_total": sum(len(r) for r in records),
            "chars_split": {"train": tr_chars, "val": va_chars, "test": te_chars},
        }

    # Shuffle multi-domain blocks cleanly inside each split so batches blend all domains.
    for split_idx, split_name in enumerate(("train", "val", "test")):
        random.Random(seed + 100 + split_idx).shuffle(split_buckets[split_name])

    orig_c2i = load_original_vocab()
    enh_c2i, enh_i2c = build_expanded_vocabulary(all_records_for_vocab, orig_c2i)

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "char_to_id.json", "w", encoding="utf-8") as fh:
        json.dump(enh_c2i, fh, indent=4)
    with open(output_dir / "id_to_char.json", "w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in enh_i2c.items()}, fh, indent=4)

    split_texts = {
        split_name: "\n\n".join(blocks)
        for split_name, blocks in split_buckets.items()
    }
    char_freq = Counter("".join(split_texts.values()))

    split_stats: dict[str, Any] = {}
    for split_name, stride in (("train", train_stride), ("val", eval_stride), ("test", eval_stride)):
        encoded = encode_split_text(split_texts[split_name], enh_c2i)
        seq_meta = write_sequence_memmaps(
            encoded=encoded,
            x_path=output_dir / f"X_{split_name}.npy",
            y_path=output_dir / f"y_{split_name}.npy",
            sequence_length=sequence_length,
            stride=stride,
        )
        split_stats[split_name] = {
            "characters": int(len(encoded)),
            **seq_meta,
        }
        del encoded

    manifest: dict[str, Any] = {
        "seed": seed,
        "original_vocab_size": len(orig_c2i),
        "expanded_vocab_size": len(enh_c2i),
        "preserved_original_ids": all(enh_c2i[ch] == idx for ch, idx in orig_c2i.items()),
        "added_characters": [enh_i2c[i] for i in range(len(orig_c2i), len(enh_c2i))],
        "sequence_length": sequence_length,
        "splits": split_stats,
        "sources": source_stats,
        "total_cleaned_characters": sum(s["chars_total"] for s in source_stats.values()),
        "character_frequency_summary": {
            "total_unique_observed": len(char_freq),
            "digits_present": [ch for ch in "0123456789" if ch in enh_c2i],
        },
    }
    with open(output_dir / "dataset_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return manifest


if __name__ == "__main__":
    summary = prepare_enhanced_dataset()
    print(json.dumps(summary, indent=2))
