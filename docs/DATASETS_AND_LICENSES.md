# Datasets and Licenses — Attribution & Preprocessing Documentation

This document records the exact training, validation, and test datasets, verified upstream licenses, preprocessing workflows, and split strategies for both **Version 1.0** and **Version 2.0** checkpoints. All Version `2.0` figures and license fields are taken verbatim from [`data/processed_enhanced/dataset_manifest.json`](../data/processed_enhanced/dataset_manifest.json) and [`src/data_loader.py`](../src/data_loader.py); all Version `1.0` figures match [`data/README.md`](../data/README.md) and [`src/sequence_builder.py`](../src/sequence_builder.py).

---

## 1. Dataset Sources & Verified Licenses

| Source Key | Hugging Face Identifier | Used In | Category | Records Sampled | Characters Total | Upstream License & Attribution Notes |
|---|---|---|---|---:|---:|---|
| `shakespeare` (`1.0`) | `sarnab/Shakespeare_Corpus` | **Version 1.0** | Literary / Creative | `7,222` lines | `1,108,170` | **MIT** *(listed on Hugging Face dataset repository)*. |
| `shakespeare` (`2.0`) | `sarnab/Shakespeare_Corpus` | **Version 2.0** | A: Literary / Creative | `374` grouped blocks | `439,049` | **MIT** *(same upstream Shakespeare source regrouped into 8-line speech blocks)*. |
| `wikitext2` | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | **Version 2.0** | B: General Modern English (Encyclopedic) | `662` prose blocks | `437,973` | **CC BY-SA 3.0 / GFDL** *(derived from Wikipedia; requires attribution and ShareAlike compliance if transformed dataset derivatives are redistributed)*. |
| `tinystories` | `roneneldan/TinyStories` | **Version 2.0** | B: General Modern English (Narrative) | `553` narratives | `438,358` | **CDLA-Sharing-1.0** *(permits computational training & sharing; redistributed/modified Enhanced Data must carry CDLA-Sharing-1.0)*. |
| `oasst1` | `OpenAssistant/oasst1` | **Version 2.0** | C: Conversational Dialogue | `1,296` threads | `732,819` | **Apache-2.0** *(permits research, modification, and commercial use with copyright & Apache-2.0 notice retention)*. |

> **License Governance Decision:** `DailyDialog` was intentionally excluded during Stage 1 planning because of non-commercial licensing restrictions, leaving strictly permissive or attribution/ShareAlike-clear open corpora in `data/processed_enhanced/`.

---

## 2. Cleaning, Normalization & Deduplication

### Version 1.0 (`src/data_preprocessing.py`)
1. Drop rows with null `text` values (`0` found out of `7,222` rows).
2. Cast to `str`, strip leading/trailing whitespace, strip carriage returns (`\r`), and remove empty lines.
3. **Preserve Duplicate Lines:** `74` unique duplicate lines (`107` total duplicate rows) were intentionally preserved so repeated dramatic cues remain intact.
4. Extract sorted unique characters (`65` tokens: `\n`, space, `! $ & ' , - . 3 : ; ?`, `A–Z`, `a–z`) saved to `data/processed/char_to_id.json` and `id_to_char.json`.

### Version 2.0 (`src/data_loader.py`)
1. **Typographic Punctuation Normalization:** Maps smart quotes (`‘’“”`), en/em dashes (`–—`), ellipsis (`…`), non-breaking spaces, `\t`, and `\r\n` cleanly to standard ASCII equivalents.
2. **NFKD Accent Folding & ASCII Filtering:** Drops combining diacritics (`NFKD`) and rejects candidate records whose non-whitespace non-ASCII symbol ratio exceeds domain thresholds (`1%–5%`).
3. **Domain-Specific Filtering:**
   - **WikiText-2:** Drops section headers (`=`), short lines `< 80` chars, and URLs; repairs tokenized spacing before punctuation (` ,` → `,`).
   - **TinyStories:** Streams concise modern stories (`150–1,400` chars) deterministically.
   - **OpenAssistant (`oasst1`):** Keeps approved (`review_result != False`, non-deleted) English trees; formats multi-turn `USER:`/`ASSISTANT:` dialogues (`<= 6` turns, ending on `ASSISTANT`), filtering out Markdown code fences (```` ``` ````) and URLs.
4. **Deduplication:** Deterministic `blake2b` (`16`-byte digest) per-record deduplication within each source before budgeted sampling (`DEFAULT_CHAR_BUDGETS`, `seed=42`).
5. **Vocabulary Expansion Preserving IDs `0..64`:** Retains exact Version `1.0` character IDs `0..64` and appends `31` sorted printable ASCII characters (`65..95`), totaling `96` unique characters (`" # % ( ) * + / 0 1 2 4 5 6 7 8 9 < = > @ [ \ ] ^ _ ` { | } ~`).

---

## 3. Data Splitting & Sequence Array Construction

| Property | Version 1.0 (`data/processed/`) | Version 2.0 (`data/processed_enhanced/`) |
|---|---|---|
| **Split Granularity** | Contiguous split on cleaned `1,108,170`-char stream (`80:10:10`) | Block-level `80:10:10` split within each domain prior to `\n\n` joining |
| **Sequence Length / Dtype** | `100` / `np.int32` | `160` / `np.int32` |
| **Train Split** | `886,436` seqs (`stride=1`) · `338.15 MB` per array *(gitignored)* | `823,479` seqs (`stride=2`, `1,647,118` chars) · `502.61 MB` per array *(gitignored)* |
| **Validation Split** | `110,717` seqs (`stride=1`) · `42.24 MB` per array *(tracked)* | `206,240` seqs (`stride=1`, `206,400` chars) · `125.88 MB` per array *(gitignored)* |
| **Test Split** | `110,717` seqs (`stride=1`, fingerprint `4497644dee827a92`) *(tracked)* | `200,285` seqs (`stride=1`, `200,445` chars, fingerprint `2e934d3401fd6ec9`) *(gitignored)* |

### Cross-Version Test Overlap Note (Verified in Stage 4)
Because Version `2.0` sampled Shakespeare lines into shuffled 8-line blocks while Version `1.0` split Shakespeare contiguously (`last 10%`), `37,299` rows inside Version `2.0`'s `0..64`-compatible test set overlap `1.0`'s `train`/`val` arrays. During Stage 4 controlled evaluation (`src/stage4_evaluation.py`), those `37,299` overlapping rows are excluded cleanly without editing any dataset file, yielding **`88,263` strictly unseen common-vocabulary test sequences**.

---

## 4. Acknowledgements & Redistribution Notes

- **Attribution:** Use of Hugging Face `datasets` and datasets `sarnab/Shakespeare_Corpus` (`MIT`), `Salesforce/wikitext` (`CC BY-SA 3.0 / GFDL`), `roneneldan/TinyStories` (`CDLA-Sharing-1.0`), and `OpenAssistant/oasst1` (`Apache-2.0`) must follow upstream license terms (ShareAlike and attribution notices where redistributed).
- **Large Array Regeneration:** Excluded `.npy` files (`data/processed/X_train.npy`, `y_train.npy` and `data/processed_enhanced/*.npy`) can be regenerated locally using `src/data_preprocessing.py` + `src/sequence_builder.py` (`1.0`) or `python -m src.data_loader` (`2.0`).
