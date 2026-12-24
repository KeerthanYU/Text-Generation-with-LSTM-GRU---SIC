
"""
Sequence builder for character-level Shakespeare text generation.

Creates input and target sequences for LSTM and GRU models.
"""

import numpy as np
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEQUENCE_LENGTH = 100
STRIDE = 1
DATA_TYPE = np.int32

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

CHUNK_SIZE = 10000


# --------------------------------------------------
# 1. Encode Text
# --------------------------------------------------

def encode_text(text, char_to_id):
    """
    Convert characters into integer IDs.

    Args:
        text (str): Cleaned text corpus.
        char_to_id (dict): Character-to-ID mapping.

    Returns:
        np.ndarray: Encoded text.
    """
    unknown_chars = set(text) - set(char_to_id)

    if unknown_chars:
        raise ValueError(
            f"Unknown characters found: {unknown_chars}"
        )

    encoded = np.array(
        [char_to_id[char] for char in text],
        dtype=DATA_TYPE
    )

    return encoded


# --------------------------------------------------
# 2. Split Corpus
# --------------------------------------------------

def split_corpus(encoded_text):
    """
    Split encoded text into contiguous train, validation,
    and test sections before creating sequences.

    This prevents sequences from crossing split boundaries.
    """
    total_length = len(encoded_text)

    if total_length <= SEQUENCE_LENGTH:
        raise ValueError(
            "Encoded corpus is too short to create sequences."
        )

    train_end = int(total_length * TRAIN_RATIO)
    validation_end = int(
        total_length * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_data = encoded_text[:train_end]
    validation_data = encoded_text[train_end:validation_end]
    test_data = encoded_text[validation_end:]

    return train_data, validation_data, test_data


# --------------------------------------------------
# 3. Create Input and Target Sequences
# --------------------------------------------------

def create_sequences(
    data,
    sequence_length=SEQUENCE_LENGTH,
    stride=STRIDE
):
    """
    Generate sliding-window input and target sequences.

    X contains 100 characters.
    y contains the next 100 characters, shifted by one.

    Returns:
        X, y: NumPy arrays with dtype int32.
    """
    if sequence_length <= 0 or stride <= 0:
        raise ValueError(
            "Sequence length and stride must be positive."
        )

    n_samples = (len(data) - sequence_length - 1) // stride + 1

    if n_samples <= 0:
        raise ValueError(
            "Not enough characters to create sequences."
        )

    windows = sliding_window_view(
        data,
        sequence_length + 1
    )[::stride]

    windows = windows[:n_samples]

    X = windows[:, :-1].astype(DATA_TYPE, copy=False)
    y = windows[:, 1:].astype(DATA_TYPE, copy=False)

    return X, y


# --------------------------------------------------
# 4. Save Sequences Efficiently
# --------------------------------------------------

def save_sequences(
    data,
    prefix,
    output_dir="data/processed",
    sequence_length=SEQUENCE_LENGTH,
    stride=STRIDE
):
    """
    Generate and save sequences using memory-mapped files.

    Suitable for large datasets.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    n_samples = (
        len(data) - sequence_length - 1
    ) // stride + 1

    if n_samples <= 0:
        raise ValueError(
            f"Not enough data for {prefix} sequences."
        )

    X_path = output_path / f"X_{prefix}.npy"
    y_path = output_path / f"y_{prefix}.npy"

    X = np.lib.format.open_memmap(
        X_path,
        mode="w+",
        dtype=DATA_TYPE,
        shape=(n_samples, sequence_length)
    )

    y = np.lib.format.open_memmap(
        y_path,
        mode="w+",
        dtype=DATA_TYPE,
        shape=(n_samples, sequence_length)
    )

    windows = sliding_window_view(
        data,
        sequence_length + 1
    )[::stride]

    for start in range(0, n_samples, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_samples)

        batch = windows[start:end]

        X[start:end] = batch[:, :-1]
        y[start:end] = batch[:, 1:]

    X.flush()
    y.flush()

    return X, y


# --------------------------------------------------
# 5. Complete Sequence Building Pipeline
# --------------------------------------------------

def build_all_sequences(
    cleaned_text,
    char_to_id,
    output_dir="data/processed"
):
    """
    Encode text, split corpus and save all six sequence files.

    Returns:
        dict: Sequence shapes and split information.
    """
    encoded_text = encode_text(
        cleaned_text,
        char_to_id
    )

    train_data, validation_data, test_data = split_corpus(
        encoded_text
    )

    splits = {
        "train": train_data,
        "val": validation_data,
        "test": test_data
    }

    results = {}

    for split_name, split_data in splits.items():
        X, y = save_sequences(
            split_data,
            prefix=split_name,
            output_dir=output_dir
        )

        results[split_name] = {
            "X_shape": X.shape,
            "y_shape": y.shape,
            "dtype": str(X.dtype)
        }

        print(
            f"{split_name}: "
            f"X={X.shape}, y={y.shape}"
        )

        del X, y

    print("Sequence generation completed!")

    return results
