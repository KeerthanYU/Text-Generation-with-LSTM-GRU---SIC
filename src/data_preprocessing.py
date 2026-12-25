
"""
Data preprocessing module for the Shakespeare character-level
text generation project.

Dataset: sarnab/Shakespeare_Corpus
"""

import json
from pathlib import Path

from datasets import load_dataset as hf_load_dataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_ID = "sarnab/Shakespeare_Corpus"
DATASET_URL = (
    "https://huggingface.co/datasets/"
    "sarnab/Shakespeare_Corpus/resolve/main/shakespeare.csv"
)

TEXT_COLUMN = "text"


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

def load_shakespeare_dataset():
    """
    Load the Shakespeare dataset from Hugging Face.

    Returns:
        pandas.DataFrame: Original dataset.
    """
    dataset = hf_load_dataset(
        "csv",
        data_files=DATASET_URL,
        split="train"
    )

    df = dataset.to_pandas()

    if TEXT_COLUMN not in df.columns:
        raise ValueError(
            f"Expected column '{TEXT_COLUMN}' not found."
        )

    return df


# --------------------------------------------------
# 2. Clean Text
# --------------------------------------------------

def clean_text(df):
    """
    Remove missing and empty records and clean whitespace.

    Repeated records are preserved.

    Args:
        df: Original dataset DataFrame.

    Returns:
        str: Combined cleaned text corpus.
    """
    if TEXT_COLUMN not in df.columns:
        raise ValueError(
            f"Expected column '{TEXT_COLUMN}' not found."
        )

    clean_df = df.dropna(subset=[TEXT_COLUMN]).copy()

    clean_df[TEXT_COLUMN] = (
        clean_df[TEXT_COLUMN]
        .astype(str)
        .str.strip()
        .str.replace("\r", "", regex=False)
    )

    clean_df = clean_df[
        clean_df[TEXT_COLUMN] != ""
    ]

    cleaned_corpus = "\n".join(
        clean_df[TEXT_COLUMN].tolist()
    )

    return cleaned_corpus


# --------------------------------------------------
# 3. Build Character Vocabulary
# --------------------------------------------------

def build_vocabulary(text):
    """
    Generate a sorted character vocabulary.

    Args:
        text (str): Cleaned text corpus.

    Returns:
        list: Unique characters in sorted order.
    """
    if not text:
        raise ValueError("Cannot build vocabulary from empty text.")

    vocabulary = sorted(set(text))

    return vocabulary


# --------------------------------------------------
# 4. Create Character Mappings
# --------------------------------------------------

def create_mappings(vocabulary):
    """
    Create character-to-ID and ID-to-character mappings.

    Args:
        vocabulary (list): Character vocabulary.

    Returns:
        tuple: char_to_id and id_to_char dictionaries.
    """
    char_to_id = {
        char: idx
        for idx, char in enumerate(vocabulary)
    }

    id_to_char = {
        idx: char
        for idx, char in enumerate(vocabulary)
    }

    return char_to_id, id_to_char


# --------------------------------------------------
# 5. Encode Text
# --------------------------------------------------

def encode_text(text, char_to_id):
    """
    Convert a character sequence into integer IDs.

    Returns:
        list: Encoded character IDs.
    """
    unknown_chars = set(text) - set(char_to_id)

    if unknown_chars:
        raise ValueError(
            f"Unknown characters found: {unknown_chars}"
        )

    return [
        char_to_id[char]
        for char in text
    ]


# --------------------------------------------------
# 6. Save Preprocessing Artifacts
# --------------------------------------------------

def save_artifacts(
    cleaned_corpus,
    vocabulary,
    char_to_id,
    id_to_char,
    output_dir="data/processed"
):
    """
    Save the cleaned corpus, vocabulary and mappings.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(
        output_path / "cleaned_text.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(cleaned_corpus)

    with open(
        output_path / "vocabulary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(vocabulary, file, ensure_ascii=False, indent=4)

    with open(
        output_path / "char_to_id.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(char_to_id, file, ensure_ascii=False, indent=4)

    with open(
        output_path / "id_to_char.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(id_to_char, file, ensure_ascii=False, indent=4)


# --------------------------------------------------
# 7. Complete Preprocessing Pipeline
# --------------------------------------------------

def preprocess_dataset(output_dir="data/processed"):
    """
    Execute the complete preprocessing pipeline.

    Returns:
        tuple: cleaned corpus, vocabulary, mappings.
    """
    df = load_shakespeare_dataset()

    cleaned_corpus = clean_text(df)

    vocabulary = build_vocabulary(cleaned_corpus)

    char_to_id, id_to_char = create_mappings(vocabulary)

    save_artifacts(
        cleaned_corpus,
        vocabulary,
        char_to_id,
        id_to_char,
        output_dir
    )

    print("Preprocessing completed successfully!")
    print("Total records:", len(df))
    print("Cleaned corpus length:", len(cleaned_corpus))
    print("Vocabulary size:", len(vocabulary))

    return (
        cleaned_corpus,
        vocabulary,
        char_to_id,
        id_to_char
    )
