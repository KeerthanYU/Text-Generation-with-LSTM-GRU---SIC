# Dataset and Preprocessing Documentation

This document details the dataset, cleaning rules, character-level tokenization, vocabulary mappings, and sliding-window sequence construction implemented in [`src/data_preprocessing.py`](../src/data_preprocessing.py), [`src/sequence_builder.py`](../src/sequence_builder.py), and [`notebooks/01_data_preprocessing.ipynb`](../notebooks/01_data_preprocessing.ipynb).

---

## 1. Source Dataset Summary

| Property | Verified Value |
|---|---|
| **Dataset ID** | `sarnab/Shakespeare_Corpus` |
| **Source URL** | `https://huggingface.co/datasets/sarnab/Shakespeare_Corpus/resolve/main/shakespeare.csv` |
| **Format & Column** | CSV, single text column named `text` (`object` dtype) |
| **Original Records** | `7,222` |
| **Missing Values (`NaN`)** | `0` |
| **Empty / Whitespace-Only Records** | `0` |
| **Duplicate Records** | `74` duplicate values (`107` total duplicate rows) — **preserved intentionally** |
| **Record Length Stats (chars)** | Mean `152.44`, Std `210.15`, Min `4`, Median `83`, 75% `175`, Max `3,080` |
| **Cleaned Corpus Length** | `1,108,170` characters (records joined with `"\n"`) |

---

## 2. Cleaning & Corpus Assembly

Implemented in `clean_text(df)` ([`src/data_preprocessing.py`](../src/data_preprocessing.py#L58)):

1. Drop rows where `text` is `NaN` (`dropna(subset=["text"])`).
2. Cast to `str`, strip leading/trailing whitespace (`.str.strip()`), and remove carriage returns (`\r`).
3. Drop any empty strings (`!= ""`). After cleaning, all `7,222` records remain intact (`0` removed).
4. **Duplicate preservation:** Repeated dialogue lines (e.g., `"CORIOLANUS: Away!"`, `"GLOUCESTER:"`) are retained so dialogue pacing and speaker turn statistics remain authentic.
5. Join all records with `"\n"` into a single `1,108,170`-character corpus.

---

## 3. Character Vocabulary & Bidirectional Mappings

`build_vocabulary(text)` extracts `sorted(set(text))` in sorted Unicode order, producing **65 unique characters**:

- **Control & whitespace (`2`):** `\n` (`0`), `' '` (`1`)
- **Punctuation & digit (`11`):** `!` (`2`), `$` (`3`), `&` (`4`), `'` (`5`), `,` (`6`), `-` (`7`), `.` (`8`), `3` (`9`), `:` (`10`), `;` (`11`), `?` (`12`)
- **Uppercase A–Z (`26`):** IDs `13` (`A`) through `38` (`Z`)
- **Lowercase a–z (`26`):** IDs `39` (`a`) through `64` (`z`)

Saved mappings in [`data/processed/char_to_id.json`](../data/processed/char_to_id.json) and [`data/processed/id_to_char.json`](../data/processed/id_to_char.json) are verified exact 1-to-1 inverses covering `0..64`:

| Index Range | Characters | Artifact Files |
|---|---|---|
| `0` | `\n` (newline) | `char_to_id.json` / `id_to_char.json` |
| `1` | `' '` (space — also used for left-padding prompts < 100 chars) | `char_to_id.json` / `id_to_char.json` |
| `2 – 12` | `!`, `$`, `&`, `'`, `,`, `-`, `.`, `3`, `:`, `;`, `?` | `char_to_id.json` / `id_to_char.json` |
| `13 – 38` | `A` – `Z` | `char_to_id.json` / `id_to_char.json` |
| `39 – 64` | `a` – `z` | `char_to_id.json` / `id_to_char.json` |

### Inference Unknown-Character Policy

Neither the training vocabulary nor the models include an `<UNK>` token. Consequently:
- `src/data_preprocessing.py` and `src/generation.py` raise `ValueError` on out-of-vocabulary characters.
- `app/ui_helpers.py` normalizes Windows `\r\n` to `\n`, validates every character against `char_to_id.json`, and blocks generation with an explicit list of unsupported characters (rather than silently stripping or altering the user's text).
- Prompts shorter than `100` characters are left-padded with `' '` (`ID = 1`); prompts longer than `100` characters slice the trailing `100` characters (`[-100:]`), matching `src/generation.py`.

---

## 4. Data Splitting & Sequence Generation

Implemented in [`src/sequence_builder.py`](../src/sequence_builder.py):

1. **Pre-sequence contiguous split (`80% : 10% : 10%`):**
   - `train_end = int(1,108,170 * 0.80) = 886,536` characters
   - `validation_end = int(1,108,170 * 0.90) = 997,353` characters (`110,817` validation chars)
   - `test_data`: remaining `110,817` characters
2. **Sliding-window sequence construction:**
   - Window size: `sequence_length + 1 = 101`, `stride = 1`, `dtype = np.int32`
   - Formula: `n_samples = (len(split) - 100 - 1) // 1 + 1` (yields `len(split) - 100` sequences)
   - `X = window[:-1]` (`100` characters), `y = window[1:]` (`100` characters shifted right by `1`)
   - Output written in chunks of `10,000` sequences using `np.lib.format.open_memmap` to avoid RAM spikes.

| Split | Character Span | `X` Shape | `y` Shape | `dtype` | On-Disk Size (per array) | Git Tracking |
|---|---|---|---|---|---|---|
| **Train** | `886,536` chars (`80%`) | `(886436, 100)` | `(886436, 100)` | `int32` | `338.15 MB` | Excluded via `.gitignore` (exceeds GitHub 100 MB limit) |
| **Validation** | `110,817` chars (`10%`) | `(110717, 100)` | `(110717, 100)` | `int32` | `42.24 MB` | Tracked in `data/processed/` |
| **Test** | `110,817` chars (`10%`) | `(110717, 100)` | `(110717, 100)` | `int32` | `42.24 MB` | Tracked in `data/processed/` (SHA-256 fingerprint: `4497644dee827a92`) |

---

## 5. Large Array Access (`X_train.npy`, `y_train.npy`)

Because `X_train.npy` and `y_train.npy` (`338.15 MB` each) exceed GitHub's `100 MB` file size limit, `.gitignore` ignores `data/processed/*.npy`. You can regenerate all six `.npy` arrays locally at any time directly from Hugging Face using:

```python
from src.data_preprocessing import preprocess_dataset
from src.sequence_builder import build_all_sequences

cleaned_corpus, _, char_to_id, _ = preprocess_dataset(output_dir="data/processed")
build_all_sequences(cleaned_corpus, char_to_id, output_dir="data/processed")
```

Team artifacts are also documented in [`data/README.md`](../data/README.md).
