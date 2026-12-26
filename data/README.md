# Data Pipeline Documentation

## 1. Dataset Overview

This project uses the Shakespeare Corpus dataset for character-level next-character prediction using LSTM and GRU models.

| Property | Details |
|---|---|
| Dataset | Shakespeare Corpus |
| Hugging Face ID | `sarnab/Shakespeare_Corpus` |
| Source | [Hugging Face](https://huggingface.co/datasets/sarnab/Shakespeare_Corpus) |
| File | `shakespeare.csv` |
| Text column | `text` |
| Original records | 7,222 |
| Cleaned corpus length | 1,108,170 characters |

The dataset is loaded using the Hugging Face Datasets library.

**Licence:** The Hugging Face listing indicates MIT. Original dataset provenance and redistribution terms should be independently confirmed.

## 2. Data Cleaning

The following preprocessing operations were performed:

1. Removed records with missing text.
2. Converted text values to strings.
3. Removed leading and trailing whitespace.
4. Removed carriage-return characters (`\r`).
5. Removed empty records.
6. Preserved repeated records, punctuation and capitalization.

The cleaned records were combined into a single text corpus using newline separators.

## 3. Exploratory Data Analysis

The following visualizations were generated:

- `character_frequency.png` – Top 20 most frequent characters.
- `text_length_distribution.png` – Distribution of text-record lengths.

These visualizations help understand the dataset's character frequency and text-length distribution.

## 4. Character Vocabulary

A character-level vocabulary was constructed by extracting unique characters from the cleaned corpus and sorting them.

**Vocabulary size: 65 unique characters.**

Two mappings were generated:

- `char_to_id`: Maps characters to integer IDs.
- `id_to_char`: Maps integer IDs back to characters.

The mappings are saved as JSON files.

## 5. Character Encoding

Each character in the cleaned corpus is converted into its corresponding integer ID using `char_to_id`.

The resulting encoded corpus is used for sequence generation.

## 6. Dataset Splitting

The encoded corpus is divided into contiguous training, validation and testing sections before sequence generation.

| Split | Ratio | Characters |
|---|---:|---:|
| Training | 80% | 886,536 |
| Validation | 10% | 110,817 |
| Testing | 10% | 110,817 |

This prevents sequences from crossing dataset split boundaries.

## 7. Sequence Generation

A sliding-window approach is used to generate input and target sequences.

| Parameter | Value |
|---|---:|
| Sequence length | 100 |
| Stride | 1 |
| Data type | `int32` |
| Prediction task | Next-character prediction |

Each input sequence contains 100 character IDs. Its target sequence is shifted by one character.

### Generated Array Shapes

| Dataset | Input X | Target y |
|---|---|---|
| Training | (886436, 100) | (886436, 100) |
| Validation | (110717, 100) | (110717, 100) |
| Testing | (110717, 100) | (110717, 100) |

NumPy memory-mapped arrays and chunk-based writing are used to handle large sequence datasets efficiently.

## 8. Generated Artifacts

### Text and Vocabulary Files

| File | Description |
|---|---|
| `cleaned_text.txt` | Combined cleaned text corpus |
| `vocabulary.json` | Character vocabulary |
| `char_to_id.json` | Character-to-ID mapping |
| `id_to_char.json` | ID-to-character mapping |

### Processed Sequence Files

| File | Description |
|---|---|
| `X_train.npy` | Training input sequences |
| `y_train.npy` | Training target sequences |
| `X_val.npy` | Validation input sequences |
| `y_val.npy` | Validation target sequences |
| `X_test.npy` | Testing input sequences |
| `y_test.npy` | Testing target sequences |
| `preprocessing_config.json` | Preprocessing configuration |

### EDA Visualizations

- `character_frequency.png`
- `text_length_distribution.png`

## 9. Implementation Files

The preprocessing pipeline is implemented in:

- `src/data_preprocessing.py` – Dataset loading, cleaning, vocabulary creation, character mappings and artifact saving.
- `src/sequence_builder.py` – Encoding, dataset splitting and sequence generation.

## 10. Verification

The implementation was tested against the existing processed artifacts.

The following checks passed:

- Cleaned corpus reproduced exactly.
- Vocabulary reproduced exactly.
- Character mappings reproduced exactly.
- All six sequence arrays matched the existing artifacts.
- Input-target shift verification passed for training, validation and testing.
- All sequence arrays use `int32`.

## 11. Artifact Storage

The processed dataset artifacts are maintained in the shared Google Drive folder:

`SIC GROUP D/Dataset_artifacts/Aditi_Data_Pipeline/`

The preprocessing notebook is maintained separately in the team's shared `Colab Notebooks` folder.

---

**Prepared by:** Team D – Data Pipeline Engineer  
**Project:** Character-Level Text Generation Using LSTM and GRU  
