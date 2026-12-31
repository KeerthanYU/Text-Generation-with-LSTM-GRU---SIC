"""Shared backend helpers for the Shakespeare LSTM vs GRU Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import weakref

import pandas as pd
import streamlit as st
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ensure_project_root_on_sys_path() -> Path:
    """Ensure the repository root is on sys.path for src.* and app.* imports."""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return PROJECT_ROOT


ensure_project_root_on_sys_path()

from src.conversation import (  # noqa: E402
    CHAT_STARTER_PROMPTS,
    DEFAULT_CHAT_LENGTH,
    DEFAULT_CHAT_REPETITION_PENALTY,
    DEFAULT_CHAT_TEMPERATURE,
    DEFAULT_CHAT_TOP_K,
    DEFAULT_ENHANCED_TEMPERATURE,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TOP_K,
    ENHANCED_CHAR_TO_ID_PATH,
    ENHANCED_ID_TO_CHAR_PATH,
    ENHANCED_MODEL_PATHS,
    ENHANCED_PRESET_PROMPTS,
    ENHANCED_SEQUENCE_LENGTH,
    ENHANCED_VOCAB_SIZE,
    MAX_CHAT_LENGTH,
    MAX_REPETITION_PENALTY,
    MAX_TOP_K,
    MIN_CHAT_LENGTH,
    MIN_REPETITION_PENALTY,
    MIN_TOP_K,
    ChatTurnResult,
    EnhancedGenerationResult,
    EnhancedPromptValidation,
    generate_chat_reply,
    generate_enhanced_text,
    get_chat_starter_prompts,
    get_enhanced_preset_prompts,
    load_enhanced_model,
    load_enhanced_vocabularies,
    validate_enhanced_prompt,
    warmup_enhanced_model,
)
from src.evaluation import (  # noqa: E402
    DEFAULT_SEED_PROMPTS,
    SEQUENCE_LENGTH as EVAL_SEQUENCE_LENGTH,
    VOCAB_SIZE as EVAL_VOCAB_SIZE,
    evaluate_generated_text,
    load_training_history,
    load_vocabulary,
    summarize_history,
)
from src.generation import SEQUENCE_LENGTH as GEN_SEQUENCE_LENGTH, generate_text  # noqa: E402

VARIANT_ORIGINAL = "Original (Shakespeare · 65)"
VARIANT_ENHANCED = "Enhanced (Modern & Chat · 96)"
ENHANCED_CURVES_PATH = PROJECT_ROOT / "results_enhanced" / "enhanced_training_curves.png"


# ==========================================
# PATHS & MODEL / UI CONFIGURATION
# ==========================================

DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHAR_TO_ID_PATH = DATA_PROCESSED_DIR / "char_to_id.json"
ID_TO_CHAR_PATH = DATA_PROCESSED_DIR / "id_to_char.json"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "LSTM_best.keras",
    "GRU": MODELS_DIR / "GRU_best.keras",
}

RESULTS_STAGE4_DIR = PROJECT_ROOT / "results_stage4"
STAGE4_RESULTS_CSV_PATH = RESULTS_STAGE4_DIR / "model_evaluation_results.csv"
STAGE4_SUMMARY_JSON_PATH = RESULTS_STAGE4_DIR / "stage4_evaluation_summary.json"
STAGE4_REPORT_MD_PATH = RESULTS_STAGE4_DIR / "model_evaluation_report.md"
STAGE4_EXAMPLES_MD_PATH = RESULTS_STAGE4_DIR / "generation_quality_examples.md"
ENHANCED_MANIFEST_PATH = ENHANCED_CHAR_TO_ID_PATH.parent / "dataset_manifest.json"
PROJECT_GITHUB_URL = "https://github.com/KeerthanYU/Text-Generation-with-LSTM-GRU---SIC"

STAGE4_GRAPH_SPECS: list[dict[str, str]] = [
    {
        "filename": "model_comparison_metrics.png",
        "title": "Stage 4 Four-Model Summary (Native & Common Leak-Free)",
        "caption": "Separates native held-out benchmarks (110,717 Shakespeare vs 200,285 Multi-Domain) from the leak-free 88,263 shared-vocabulary subset.",
    },
    {
        "filename": "efficiency_and_speed_comparison.png",
        "title": "Parameters, Model Size & CPU Generation Speed",
        "caption": "Trainable parameters, saved .keras file footprint, and warmed @tf.function generation throughput (chars/s).",
    },
    {
        "filename": "generation_diversity_and_quality.png",
        "title": "Shared-Prompt Generation Diversity & Repetition",
        "caption": "Word Type-Token Ratio (TTR) and 3-gram repetition rate across temperatures 0.5, 0.8, and 1.2.",
    },
    {
        "filename": "training_convergence_all_versions.png",
        "title": "Training & Validation Loss Curves (1.0 & 2.0)",
        "caption": "Side-by-side training progression across local 1.0 runs and Colab T4 2.0 continued training.",
    },
]

HISTORY_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "LSTM_history.json",
    "GRU": MODELS_DIR / "GRU_history.json",
}

COMPARISON_CSV_PATH = RESULTS_DIR / "comparison.csv"
COMPARISON_METRICS_PATH = RESULTS_DIR / "lstm_gru_comparison_metrics"
GENERATION_ANALYSIS_PATH = RESULTS_DIR / "lstm_gru_generation_analysis"

VOCAB_SIZE = 65
SEQUENCE_LENGTH = 100

MIN_GEN_LENGTH = 50
DEFAULT_GEN_LENGTH = 200
MAX_GEN_LENGTH = 500
STEP_GEN_LENGTH = 50

MIN_TEMPERATURE = 0.2
DEFAULT_TEMPERATURE = 0.8
MAX_TEMPERATURE = 1.5
STEP_TEMPERATURE = 0.1

DEFAULT_RANDOM_SEED = 42
MAX_RANDOM_SEED = 2**31 - 1

RESULT_GRAPH_SPECS: list[dict[str, str]] = [
    {
        "filename": "test_loss_comparison.png",
        "title": "Test Loss Comparison",
        "category": "Test Performance",
        "caption": "Lower sparse categorical cross-entropy indicates better generalization on 110,717 test sequences.",
    },
    {
        "filename": "test_accuracy_comparison.png",
        "title": "Test Accuracy Comparison",
        "category": "Test Performance",
        "caption": "Character-level accuracy evaluated on the held-out test split.",
    },
    {
        "filename": "perplexity_comparison.png",
        "title": "Perplexity Comparison",
        "category": "Test Performance",
        "caption": "Perplexity = exp(test_loss); lower perplexity indicates higher next-character confidence.",
    },
    {
        "filename": "parameter_comparison.png",
        "title": "Parameter Count Comparison",
        "category": "Efficiency & Size",
        "caption": "GRU uses 115,777 trainable parameters compared to 148,289 for LSTM (21.92% reduction).",
    },
    {
        "filename": "model_file_size_comparison.png",
        "title": "Saved Model File Size (.keras)",
        "category": "Efficiency & Size",
        "caption": "Disk footprint of the saved Keras checkpoints.",
    },
    {
        "filename": "inference_time_comparison.png",
        "title": "Test Set Evaluation Time",
        "category": "Efficiency & Size",
        "caption": "Wall-clock CPU evaluation duration over 110,717 test sequences.",
    },
    {
        "filename": "training_loss_comparison.png",
        "title": "Training Loss Across Epochs",
        "category": "Training Dynamics",
        "caption": "Epoch-by-epoch training loss from LSTM_history.json and GRU_history.json.",
    },
    {
        "filename": "validation_loss_comparison.png",
        "title": "Validation Loss Across Epochs",
        "category": "Training Dynamics",
        "caption": "Epoch-by-epoch validation loss highlighting best checkpoints (Epoch 2 for LSTM, Epoch 1 for GRU).",
    },
    {
        "filename": "train_val_loss_curves.png",
        "title": "Training vs Validation Loss (Overfitting Check)",
        "category": "Training Dynamics",
        "caption": "Comparison of training and validation loss curves across early-stopped epochs.",
    },
    {
        "filename": "train_val_accuracy_curves.png",
        "title": "Training vs Validation Accuracy Curves",
        "category": "Training Dynamics",
        "caption": "Character-level training and validation accuracy progression.",
    },
    {
        "filename": "generation_diversity_comparison.png",
        "title": "Text Generation Diversity Across Temperatures",
        "category": "Generation Behavior",
        "caption": "Type-Token Ratio (TTR) and 3-gram repetition rate across temperatures 0.5, 1.0, and 1.5.",
    },
]


# ==========================================
# STRUCTURED RESULT DATACLASSES
# ==========================================

@dataclass(frozen=True)
class ModelVersionSpec:
    """Immutable metadata isolating 1.0 (Original) vs 2.0 (Enhanced) model generations."""

    version_label: str
    generation: str
    architecture: str
    checkpoint_name: str
    vocab_size: int
    sequence_length: int
    parameter_count: int
    description: str


MODEL_VERSION_SPECS: dict[str, ModelVersionSpec] = {
    "LSTM 1.0": ModelVersionSpec(
        version_label="LSTM 1.0",
        generation="1.0",
        architecture="LSTM",
        checkpoint_name="LSTM_best.keras",
        vocab_size=VOCAB_SIZE,
        sequence_length=SEQUENCE_LENGTH,
        parameter_count=148289,
        description="Original Shakespeare LSTM (65-char vocab, 100-char context)",
    ),
    "GRU 1.0": ModelVersionSpec(
        version_label="GRU 1.0",
        generation="1.0",
        architecture="GRU",
        checkpoint_name="GRU_best.keras",
        vocab_size=VOCAB_SIZE,
        sequence_length=SEQUENCE_LENGTH,
        parameter_count=115777,
        description="Original Shakespeare GRU (65-char vocab, 100-char context)",
    ),
    "LSTM 2.0": ModelVersionSpec(
        version_label="LSTM 2.0",
        generation="2.0",
        architecture="LSTM",
        checkpoint_name="lstm_enhanced.keras",
        vocab_size=ENHANCED_VOCAB_SIZE,
        sequence_length=ENHANCED_SEQUENCE_LENGTH,
        parameter_count=156256,
        description="Enhanced multi-domain LSTM (96-char vocab, 160-char context)",
    ),
    "GRU 2.0": ModelVersionSpec(
        version_label="GRU 2.0",
        generation="2.0",
        architecture="GRU",
        checkpoint_name="gru_enhanced.keras",
        vocab_size=ENHANCED_VOCAB_SIZE,
        sequence_length=ENHANCED_SEQUENCE_LENGTH,
        parameter_count=123744,
        description="Enhanced multi-domain GRU (96-char vocab, 160-char context)",
    ),
}

ALL_MODEL_VERSIONS: tuple[str, ...] = ("LSTM 1.0", "GRU 1.0", "LSTM 2.0", "GRU 2.0")
NEW_GEN_SELECTOR_OPTIONS: tuple[str, ...] = (
    "LSTM 1.0",
    "GRU 1.0",
    "LSTM 2.0",
    "GRU 2.0",
    "Compare Models",
)
CONVERSATIONAL_MODEL_VERSIONS: tuple[str, ...] = ("LSTM 2.0", "GRU 2.0")


@dataclass(frozen=True)
class SkippedModelInfo:
    """Details explaining why a model version was skipped for a prompt."""

    version_label: str
    checkpoint_name: str
    vocab_size: int
    unsupported_chars: list[str]
    reason: str


@dataclass(frozen=True)
class MixedPromptValidationResult:
    """Per-model independent validation outcome without mutating input characters."""

    normalized_prompt: str
    eligible_versions: list[str]
    skipped_models: list[SkippedModelInfo]
    per_model_results: dict[str, Any]
    has_any_valid: bool
    all_valid: bool
    active_sequence_length: int
    summary_error_message: str | None


@dataclass(frozen=True)
class PromptValidationResult:
    """Validation outcome and sequence window metadata for a user seed prompt."""

    is_valid: bool
    normalized_prompt: str
    unsupported_chars: list[str]
    error_message: str | None
    char_count: int
    is_short_prompt: bool
    padding_chars_needed: int
    truncated_chars: int


@dataclass(frozen=True)
class GenerationResult:
    """Structured output and quantitative metrics from a single generation run."""

    model_name: str
    checkpoint_name: str
    prompt: str
    full_text: str
    continuation: str
    num_chars_requested: int
    num_chars_generated: int
    temperature: float
    random_seed: int | None
    elapsed_seconds: float
    chars_per_second: float
    metrics: dict[str, Any]
    engine_used: str
    top_k: int = 0
    repetition_penalty: float = 1.0
    model_variant: str = "Original"
    stop_reason: str = "max_length"
    model_version: str = ""


# ==========================================
# VALIDATION HELPERS
# ==========================================

def validate_model_name(model_name: str) -> str:
    """Validate and normalize a model identifier to 'LSTM' or 'GRU'."""
    if not isinstance(model_name, str):
        raise ValueError(f"Model name must be a string, got {type(model_name).__name__}.")
    normalized = model_name.strip().upper()
    if normalized not in MODEL_PATHS:
        supported = ", ".join(MODEL_PATHS.keys())
        raise ValueError(f"Unsupported model {model_name!r}. Choose one of: {supported}.")
    return normalized


def validate_generation_length(num_chars: Any) -> int:
    """Validate requested generation length against project UI/backend bounds."""
    if isinstance(num_chars, bool) or not isinstance(num_chars, int):
        raise ValueError(
            f"Generation length must be an integer between {MIN_GEN_LENGTH} and {MAX_GEN_LENGTH}."
        )
    if num_chars < MIN_GEN_LENGTH or num_chars > MAX_GEN_LENGTH:
        raise ValueError(
            f"Generation length ({num_chars}) must be between {MIN_GEN_LENGTH} and {MAX_GEN_LENGTH}."
        )
    return num_chars


def validate_temperature(temperature: Any) -> float:
    """Validate temperature against project bounds [0.2, 1.5]."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(
            f"Temperature must be a number between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}."
        )
    value = float(temperature)
    if not math.isfinite(value):
        raise ValueError("Temperature must be a finite number.")
    eps = 1e-9
    if value < MIN_TEMPERATURE - eps or value > MAX_TEMPERATURE + eps:
        raise ValueError(
            f"Temperature ({value}) must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}."
        )
    # Clamp tiny floating-point slider drift cleanly inside [0.2, 1.5].
    clamped = min(max(value, MIN_TEMPERATURE), MAX_TEMPERATURE)
    return round(clamped, 4)


def validate_random_seed(random_seed: Any, use_seed: bool = False) -> int | None:
    """Validate optional reproducibility seed."""
    if not use_seed and random_seed is None:
        return None
    if random_seed is None:
        raise ValueError("Random seed cannot be None when reproducibility is enabled.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("Random seed must be a non-negative integer.")
    if random_seed < 0 or random_seed > MAX_RANDOM_SEED:
        raise ValueError(f"Random seed must be between 0 and {MAX_RANDOM_SEED}.")
    return random_seed


def validate_generation_params(
    num_chars: Any,
    temperature: Any,
    random_seed: Any = None,
    use_seed: bool = False,
) -> tuple[int, float, int | None]:
    """Validate all generation parameters consistently in backend helpers."""
    valid_len = validate_generation_length(num_chars)
    valid_temp = validate_temperature(temperature)
    valid_seed = validate_random_seed(random_seed, use_seed=use_seed)
    return valid_len, valid_temp, valid_seed


def normalize_prompt(seed_text: str) -> str:
    """Normalize Windows CRLF line endings to LF without altering any other character."""
    if not isinstance(seed_text, str):
        raise ValueError(f"Seed prompt must be a string, got {type(seed_text).__name__}.")
    return seed_text.replace("\r\n", "\n")


def _format_unsupported_char(ch: str) -> str:
    """Return a clear, user-readable label for an unsupported character."""
    special_names = {
        "\r": "\\r (carriage return)",
        "\t": "\\t (tab)",
    }
    if ch in special_names:
        return special_names[ch]
    return repr(ch)


def validate_prompt(seed_text: str, char_to_id: dict[str, int]) -> PromptValidationResult:
    """
    Validate a user prompt against the 65-character vocabulary without silently
    removing or substituting unsupported characters (aside from \\r\\n -> \\n).
    """
    if not isinstance(seed_text, str):
        return PromptValidationResult(
            is_valid=False,
            normalized_prompt="",
            unsupported_chars=[],
            error_message="Prompt must be a text string.",
            char_count=0,
            is_short_prompt=True,
            padding_chars_needed=SEQUENCE_LENGTH,
            truncated_chars=0,
        )

    normalized = normalize_prompt(seed_text)
    char_count = len(normalized)

    if not normalized or not normalized.strip():
        return PromptValidationResult(
            is_valid=False,
            normalized_prompt=normalized,
            unsupported_chars=[],
            error_message="Prompt cannot be empty or contain only whitespace.",
            char_count=char_count,
            is_short_prompt=True,
            padding_chars_needed=max(0, SEQUENCE_LENGTH - char_count),
            truncated_chars=0,
        )

    seen: set[str] = set()
    unsupported: list[str] = []
    for ch in normalized:
        if ch not in char_to_id and ch not in seen:
            seen.add(ch)
            unsupported.append(ch)

    if unsupported:
        formatted = ", ".join(_format_unsupported_char(ch) for ch in unsupported)
        return PromptValidationResult(
            is_valid=False,
            normalized_prompt=normalized,
            unsupported_chars=unsupported,
            error_message=(
                f"Unsupported character(s) found in prompt: {formatted}. "
                "Please edit the prompt to use only supported characters "
                "(A-Z, a-z, space, newline, '3', and punctuation ! $ & ' , - . : ; ?)."
            ),
            char_count=char_count,
            is_short_prompt=char_count < SEQUENCE_LENGTH,
            padding_chars_needed=max(0, SEQUENCE_LENGTH - char_count),
            truncated_chars=max(0, char_count - SEQUENCE_LENGTH),
        )

    return PromptValidationResult(
        is_valid=True,
        normalized_prompt=normalized,
        unsupported_chars=[],
        error_message=None,
        char_count=char_count,
        is_short_prompt=char_count < SEQUENCE_LENGTH,
        padding_chars_needed=max(0, SEQUENCE_LENGTH - char_count),
        truncated_chars=max(0, char_count - SEQUENCE_LENGTH),
    )


def require_valid_prompt(seed_text: str, char_to_id: dict[str, int]) -> PromptValidationResult:
    """Validate prompt and raise ValueError with detailed diagnostics if invalid."""
    result = validate_prompt(seed_text, char_to_id)
    if not result.is_valid:
        raise ValueError(result.error_message or "Invalid prompt.")
    return result


def prepare_input_ids(
    normalized_prompt: str,
    char_to_id: dict[str, int],
    sequence_length: int = SEQUENCE_LENGTH,
) -> list[int]:
    """
    Encode a validated prompt to a fixed-length sequence of integer IDs
    using the exact left-space padding and tail truncation logic of src/generation.py.
    """
    if " " not in char_to_id:
        raise ValueError("Space character ' ' is required in char_to_id for left-padding.")

    input_ids = [char_to_id[ch] for ch in normalized_prompt]
    input_ids = input_ids[-sequence_length:]
    if len(input_ids) < sequence_length:
        pad_id = char_to_id[" "]
        input_ids = [pad_id] * (sequence_length - len(input_ids)) + input_ids
    return input_ids


# ==========================================
# VOCABULARY & MODEL LOADING
# ==========================================

def load_vocabularies(
    char_to_id_path: Path = CHAR_TO_ID_PATH,
    id_to_char_path: Path = ID_TO_CHAR_PATH,
) -> tuple[dict[str, int], dict[int, str]]:
    """
    Load and verify the 65-character vocabulary mappings from disk.
    Reuses src.evaluation.load_vocabulary and enforces strict bijectivity checks.
    """
    c2i_path = Path(char_to_id_path)
    i2c_path = Path(id_to_char_path)
    if not c2i_path.is_file():
        raise FileNotFoundError(f"char_to_id mapping file not found: {c2i_path}")
    if not i2c_path.is_file():
        raise FileNotFoundError(f"id_to_char mapping file not found: {i2c_path}")

    char_to_id, id_to_char = load_vocabulary(c2i_path, i2c_path)

    if len(char_to_id) != VOCAB_SIZE or len(id_to_char) != VOCAB_SIZE:
        raise ValueError(
            f"Expected vocabulary size {VOCAB_SIZE}, got "
            f"char_to_id={len(char_to_id)}, id_to_char={len(id_to_char)}."
        )

    expected_ids = set(range(VOCAB_SIZE))
    if set(id_to_char.keys()) != expected_ids:
        raise ValueError("id_to_char keys do not form contiguous integers 0..64.")
    if set(char_to_id.values()) != expected_ids:
        raise ValueError("char_to_id values do not form contiguous integers 0..64.")

    for ch, idx in char_to_id.items():
        if id_to_char.get(idx) != ch:
            raise ValueError(
                f"Vocabulary inverse mismatch for character {ch!r} -> {idx} -> {id_to_char.get(idx)!r}."
            )

    if " " not in char_to_id:
        raise ValueError("Vocabulary is missing space character ' ' needed for padding.")

    return char_to_id, id_to_char


def load_trained_model(model_name: str) -> tf.keras.Model:
    """
    Load a trained best inference checkpoint (compile=False) and verify its I/O shapes.
    """
    canonical_name = validate_model_name(model_name)
    model_path = MODEL_PATHS[canonical_name]
    if not model_path.is_file():
        raise FileNotFoundError(f"{canonical_name} checkpoint not found: {model_path}")

    model = tf.keras.models.load_model(str(model_path), compile=False)

    expected_in = (None, SEQUENCE_LENGTH)
    expected_out = (None, SEQUENCE_LENGTH, VOCAB_SIZE)
    if tuple(model.input_shape) != expected_in:
        raise ValueError(
            f"{canonical_name} input_shape mismatch: expected {expected_in}, got {model.input_shape}."
        )
    if tuple(model.output_shape) != expected_out:
        raise ValueError(
            f"{canonical_name} output_shape mismatch: expected {expected_out}, got {model.output_shape}."
        )
    return model


def get_preset_prompts(char_to_id: dict[str, int] | None = None) -> dict[str, str]:
    """
    Return the three existing evaluation prompts from src/evaluation.py mapped
    to readable single-line labels. Validates compatibility if char_to_id is provided.
    """
    presets: dict[str, str] = {}
    for prompt in DEFAULT_SEED_PROMPTS:
        label = prompt.replace("\n", " / ")
        if char_to_id is not None:
            require_valid_prompt(prompt, char_to_id)
        presets[label] = prompt
    return presets


_COMPILED_STEP_CACHE: weakref.WeakKeyDictionary[tf.keras.Model, Any] = (
    weakref.WeakKeyDictionary()
)


def _prepare_validated_generation_inputs(
    model_name: str,
    seed_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str] | dict[str, str],
    num_chars: int,
    temperature: float,
    random_seed: int | None,
    use_seed: bool,
) -> tuple[str, int, float, int | None, str, dict[int, str]]:
    """Validate all parameters and normalize prompt/mappings prior to generation."""
    canonical_name = validate_model_name(model_name)
    valid_len, valid_temp, valid_seed = validate_generation_params(
        num_chars=num_chars,
        temperature=temperature,
        random_seed=random_seed,
        use_seed=use_seed,
    )
    prompt_info = require_valid_prompt(seed_text, char_to_id)
    normalized_id_to_char = {int(k): v for k, v in id_to_char.items()}
    return (
        canonical_name,
        valid_len,
        valid_temp,
        valid_seed,
        prompt_info.normalized_prompt,
        normalized_id_to_char,
    )


def _build_generation_result(
    model_name: str,
    normalized_prompt: str,
    full_text: str,
    char_to_id: dict[str, int],
    num_chars_requested: int,
    temperature: float,
    random_seed: int | None,
    elapsed_seconds: float,
    engine_used: str,
) -> GenerationResult:
    """Package generated text, timing, and objective diversity metrics."""
    continuation = full_text[len(normalized_prompt):]
    metrics = evaluate_generated_text(
        continuation_text=continuation,
        reference_vocab=set(char_to_id.keys()),
    )
    chars_per_second = (len(continuation) / elapsed_seconds) if elapsed_seconds > 0 else 0.0

    return GenerationResult(
        model_name=model_name,
        checkpoint_name=MODEL_PATHS[model_name].name,
        prompt=normalized_prompt,
        full_text=full_text,
        continuation=continuation,
        num_chars_requested=num_chars_requested,
        num_chars_generated=len(continuation),
        temperature=temperature,
        random_seed=random_seed,
        elapsed_seconds=elapsed_seconds,
        chars_per_second=chars_per_second,
        metrics=metrics,
        engine_used=engine_used,
    )


# ==========================================
# BASELINE TEXT GENERATION WRAPPER
# ==========================================

def generate_text_baseline(
    model: tf.keras.Model,
    model_name: str,
    seed_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    num_chars: int = DEFAULT_GEN_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    random_seed: int | None = None,
    use_seed: bool = False,
) -> GenerationResult:
    """
    Validate inputs and run character generation via src.generation.generate_text.
    """
    (
        canonical_name,
        valid_len,
        valid_temp,
        valid_seed,
        normalized_prompt,
        normalized_id_to_char,
    ) = _prepare_validated_generation_inputs(
        model_name=model_name,
        seed_text=seed_text,
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        num_chars=num_chars,
        temperature=temperature,
        random_seed=random_seed,
        use_seed=use_seed,
    )

    if valid_seed is not None:
        tf.random.set_seed(valid_seed)

    start_time = time.perf_counter()
    full_text = generate_text(
        model=model,
        seed_text=normalized_prompt,
        char_to_id=char_to_id,
        id_to_char=normalized_id_to_char,
        num_chars=valid_len,
        temperature=valid_temp,
    )
    elapsed_seconds = time.perf_counter() - start_time

    return _build_generation_result(
        model_name=canonical_name,
        normalized_prompt=normalized_prompt,
        full_text=full_text,
        char_to_id=char_to_id,
        num_chars_requested=valid_len,
        temperature=valid_temp,
        random_seed=valid_seed,
        elapsed_seconds=elapsed_seconds,
        engine_used="baseline_src_generation",
    )


# ==========================================
# COMPILED STATELESS GENERATION ENGINE
# ==========================================

def get_compiled_step_fn(model: tf.keras.Model):
    """
    Return a cached @tf.function-compiled single-step inference callable for a
    loaded stateless (1, SEQUENCE_LENGTH) -> (1, VOCAB_SIZE) logits model.
    """
    cached = _COMPILED_STEP_CACHE.get(model)
    if cached is not None:
        return cached

    @tf.function(
        input_signature=[tf.TensorSpec(shape=(1, SEQUENCE_LENGTH), dtype=tf.int32)],
        reduce_retracing=True,
    )
    def _compiled_step(window: tf.Tensor) -> tf.Tensor:
        return model(window, training=False)[:, -1, :]

    _COMPILED_STEP_CACHE[model] = _compiled_step
    return _compiled_step


def warmup_compiled_model(model: tf.keras.Model) -> None:
    """Trigger graph tracing once on a zero tensor so interactive calls stay fast."""
    step_fn = get_compiled_step_fn(model)
    dummy_window = tf.zeros((1, SEQUENCE_LENGTH), dtype=tf.int32)
    _ = step_fn(dummy_window)


def predict_next_logits_compiled(
    model: tf.keras.Model,
    window_ids: list[int] | Any,
) -> Any:
    """Predict final-timestep logits (shape=(65,)) using the compiled step."""
    step_fn = get_compiled_step_fn(model)
    window_tensor = tf.constant([list(window_ids[-SEQUENCE_LENGTH:])], dtype=tf.int32)
    return step_fn(window_tensor)[0].numpy()


def generate_text_optimized(
    model: tf.keras.Model,
    model_name: str,
    seed_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    num_chars: int = DEFAULT_GEN_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    random_seed: int | None = None,
    use_seed: bool = False,
) -> GenerationResult:
    """
    Generate text using a @tf.function-compiled stateless sliding-window step
    on the exact trained model weights, preserving bit-exact baseline logits.
    """
    (
        canonical_name,
        valid_len,
        valid_temp,
        valid_seed,
        normalized_prompt,
        normalized_id_to_char,
    ) = _prepare_validated_generation_inputs(
        model_name=model_name,
        seed_text=seed_text,
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        num_chars=num_chars,
        temperature=temperature,
        random_seed=random_seed,
        use_seed=use_seed,
    )

    input_ids = prepare_input_ids(normalized_prompt, char_to_id, SEQUENCE_LENGTH)
    step_fn = get_compiled_step_fn(model)

    if valid_seed is not None:
        tf.random.set_seed(valid_seed)

    temp_tensor = tf.constant(valid_temp, dtype=tf.float32)
    generated_chars: list[str] = []

    start_time = time.perf_counter()
    for _ in range(valid_len):
        window_tensor = tf.constant([input_ids[-SEQUENCE_LENGTH:]], dtype=tf.int32)
        logits = step_fn(window_tensor)[0]
        scaled_logits = logits / temp_tensor
        predicted_id = int(
            tf.random.categorical(
                tf.expand_dims(scaled_logits, axis=0),
                num_samples=1,
            )[0, 0].numpy()
        )
        generated_chars.append(normalized_id_to_char[predicted_id])
        input_ids.append(predicted_id)
    elapsed_seconds = time.perf_counter() - start_time

    full_text = normalized_prompt + "".join(generated_chars)
    return _build_generation_result(
        model_name=canonical_name,
        normalized_prompt=normalized_prompt,
        full_text=full_text,
        char_to_id=char_to_id,
        num_chars_requested=valid_len,
        temperature=valid_temp,
        random_seed=valid_seed,
        elapsed_seconds=elapsed_seconds,
        engine_used="compiled_tf_function",
    )


def generate_text_with_fallback(
    model: tf.keras.Model,
    model_name: str,
    seed_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    num_chars: int = DEFAULT_GEN_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    random_seed: int | None = None,
    use_seed: bool = False,
) -> GenerationResult:
    """
    Run compiled generation and fall back to baseline src.generation if TF graph
    compilation encounters a runtime failure (never swallowing validation errors).
    """
    try:
        return generate_text_optimized(
            model=model,
            model_name=model_name,
            seed_text=seed_text,
            char_to_id=char_to_id,
            id_to_char=id_to_char,
            num_chars=num_chars,
            temperature=temperature,
            random_seed=random_seed,
            use_seed=use_seed,
        )
    except ValueError:
        raise
    except Exception:
        return generate_text_baseline(
            model=model,
            model_name=model_name,
            seed_text=seed_text,
            char_to_id=char_to_id,
            id_to_char=id_to_char,
            num_chars=num_chars,
            temperature=temperature,
            random_seed=random_seed,
            use_seed=use_seed,
        )


# ==========================================
# EVALUATION DATA & DASHBOARD LOADERS
# ==========================================

def load_comparison_table(csv_path: Path = COMPARISON_CSV_PATH) -> pd.DataFrame:
    """Load the committed LSTM vs GRU comparison CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Comparison CSV not found: {path}")
    return pd.read_csv(path)


def load_training_histories() -> dict[str, dict[str, Any]]:
    """Load raw epoch histories and summaries for both LSTM and GRU."""
    histories: dict[str, dict[str, Any]] = {}
    for model_name, path in HISTORY_PATHS.items():
        raw = load_training_history(path)
        histories[model_name] = {
            "raw": raw,
            "summary": summarize_history(raw, model_name=model_name),
        }
    return histories


def _load_json_file(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file regardless of filename extension."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_comparison_metrics(path: Path = COMPARISON_METRICS_PATH) -> dict[str, Any]:
    """Load detailed evaluation metrics from results/lstm_gru_comparison_metrics."""
    return _load_json_file(path)


def load_generation_analysis(path: Path = GENERATION_ANALYSIS_PATH) -> dict[str, Any]:
    """Load temperature diversity/timing experiments from results/lstm_gru_generation_analysis."""
    return _load_json_file(path)


def get_available_result_graphs(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """Return metadata and paths for all existing static evaluation PNG graphs."""
    base_dir = Path(results_dir)
    graphs: list[dict[str, Any]] = []
    for spec in RESULT_GRAPH_SPECS:
        graph_path = base_dir / spec["filename"]
        if graph_path.is_file():
            graphs.append({**spec, "path": graph_path})
    return graphs


def load_evaluation_bundle() -> dict[str, Any]:
    """Load all evaluation tables, histories, generation stats, and graph paths."""
    return {
        "comparison_df": load_comparison_table(),
        "histories": load_training_histories(),
        "comparison_metrics": load_comparison_metrics(),
        "generation_analysis": load_generation_analysis(),
        "graphs": get_available_result_graphs(),
    }


def get_stage4_result_graphs(results_dir: Path = RESULTS_STAGE4_DIR) -> list[dict[str, Any]]:
    """Return metadata and paths for all committed Stage 4 comparison PNG graphs."""
    base_dir = Path(results_dir)
    graphs: list[dict[str, Any]] = []
    for spec in STAGE4_GRAPH_SPECS:
        graph_path = base_dir / spec["filename"]
        if graph_path.is_file():
            graphs.append({**spec, "path": graph_path})
    return graphs


def load_stage4_evaluation_bundle(results_dir: Path = RESULTS_STAGE4_DIR) -> dict[str, Any]:
    """Load Stage 4 four-model CSV, structured JSON summary, and PNG visual artifacts."""
    base_dir = Path(results_dir)
    csv_path = base_dir / "model_evaluation_results.csv"
    summary_path = base_dir / "stage4_evaluation_summary.json"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Stage 4 comparison CSV not found: {csv_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Stage 4 evaluation summary JSON not found: {summary_path}")

    return {
        "results_df": pd.read_csv(csv_path),
        "summary": _load_json_file(summary_path),
        "graphs": get_stage4_result_graphs(base_dir),
    }


def load_stage4_report_texts(results_dir: Path = RESULTS_STAGE4_DIR) -> dict[str, str]:
    """Load committed Stage 4 Markdown report and examples text when available."""
    base_dir = Path(results_dir)
    texts: dict[str, str] = {}
    for key, filename in (
        ("report_md", "model_evaluation_report.md"),
        ("examples_md", "generation_quality_examples.md"),
    ):
        path = base_dir / filename
        if path.is_file():
            texts[key] = path.read_text(encoding="utf-8")
    return texts


def load_project_dataset_catalog(manifest_path: Path = ENHANCED_MANIFEST_PATH) -> dict[str, Any]:
    """Return verified dataset metadata and licenses for Version 1.0 and Version 2.0."""
    v1_summary: dict[str, Any] = {
        "dataset_id": "sarnab/Shakespeare_Corpus",
        "records": 7222,
        "cleaned_chars": 1108170,
        "vocab_size": VOCAB_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "stride": 1,
        "splits": {"train": 886436, "val": 110717, "test": 110717},
        "license": "MIT",
    }
    manifest: dict[str, Any] = {}
    path = Path(manifest_path)
    if path.is_file():
        manifest = _load_json_file(path)

    return {
        "v1": v1_summary,
        "v2_manifest": manifest,
    }


# ==========================================
# DOWNLOAD EXPORT FORMATTERS
# ==========================================

def format_generation_download_txt(result: GenerationResult) -> str:
    """Format a single generation result as plain text with a concise metadata header."""
    seed_label = str(result.random_seed) if result.random_seed is not None else "Not fixed (random)"
    model_display = result.model_version or result.model_name
    lines = [
        "=== Character-Level Text Generation Output ===",
        f"Model: {model_display} ({result.checkpoint_name})",
    ]
    if result.model_variant != "Original":
        lines.append(
            f"Generation: {result.model_variant} ({ENHANCED_SEQUENCE_LENGTH}-char context, "
            f"{ENHANCED_VOCAB_SIZE}-char vocab)"
        )
    lines.extend(
        [
            f"Prompt: {result.prompt!r}",
            f"Temperature: {result.temperature}",
        ]
    )
    if result.top_k > 0 or result.repetition_penalty > 1.0:
        lines.append(
            f"Sampling Controls: Top-K={result.top_k or 'Disabled'}, "
            f"Repetition Penalty={result.repetition_penalty:.2f}, Stop={result.stop_reason}"
        )
    lines.extend(
        [
            f"Generation Length: {result.num_chars_generated} characters",
            f"Random Seed: {seed_label}",
            f"Generation Time: {result.elapsed_seconds:.3f} s ({result.chars_per_second:.1f} chars/s)",
            "==============================================",
            "",
            result.full_text,
            "",
        ]
    )
    return "\n".join(lines)


def format_comparison_download_txt(
    lstm_result: GenerationResult,
    gru_result: GenerationResult,
) -> str:
    """Format side-by-side comparison generation outputs into a plain text export."""
    return format_multi_comparison_download_txt([lstm_result, gru_result])


def format_multi_comparison_download_txt(
    results: list[GenerationResult] | dict[str, GenerationResult],
    skipped_models: list[dict[str, Any]] | None = None,
) -> str:
    """Format one or more versioned generation outputs into a plain text export."""
    results_list = list(results.values()) if isinstance(results, dict) else list(results)
    if not results_list:
        return ""
    first = results_list[0]
    seed_label = str(first.random_seed) if first.random_seed is not None else "Not fixed (random)"
    is_two_model_baseline = (
        len(results_list) == 2
        and results_list[0].model_name == "LSTM"
        and results_list[1].model_name == "GRU"
        and results_list[0].model_variant == "Original"
        and results_list[1].model_variant == "Original"
        and not skipped_models
    )
    lines = [
        "=== LSTM vs GRU Text Generation Comparison ==="
        if is_two_model_baseline
        else "=== Model Version Text Generation Comparison ===",
        f"Models Generated: {', '.join(r.model_version or r.model_name for r in results_list)}",
    ]
    if skipped_models:
        lines.append(
            "Skipped Models: "
            + "; ".join(str(s.get("reason") or s.get("version_label", "")) for s in skipped_models)
        )
    lines.extend(
        [
            f"Prompt: {first.prompt!r}",
            f"Temperature: {first.temperature}",
            f"Generation Length: {first.num_chars_requested} characters",
            f"Random Seed: {seed_label}",
        ]
    )
    for res in results_list:
        label = res.model_version or res.model_name
        lines.append(
            f"{label} Time: {res.elapsed_seconds:.3f} s ({res.chars_per_second:.1f} chars/s)"
        )
    lines.append("==============================================")
    for res in results_list:
        label = res.model_version or res.model_name
        lines.extend(["", f"--- {label} ({res.checkpoint_name}) Output ---", res.full_text])
    lines.append("")
    return "\n".join(lines)


def format_chat_transcript_txt(turns: list[dict[str, Any]]) -> str:
    """Format multi-turn Conversational AI session into a downloadable plain text transcript."""
    lines = [
        "=== SIC Neural Text Studio — Conversational AI Transcript ===",
        "Models: Character-Level LSTM 2.0 / GRU 2.0 (160-char context, 96-char vocab)",
        "Note: Generated locally without Transformers or external LLM APIs.",
        "================================================================",
        "",
    ]
    for idx, turn in enumerate(turns, start=1):
        model_disp = turn.get("model_version") or f"{turn.get('model_name', 'LSTM')} 2.0"
        lines.append(f"[Turn {idx} · {model_disp}]")
        lines.append(f"USER: {turn.get('user_message', '')}")
        lines.append(f"ASSISTANT: {turn.get('reply', '')}")
        lines.append(
            f"  Metrics: {turn.get('num_chars_generated', 0)} chars | "
            f"{turn.get('elapsed_seconds', 0.0):.2f}s | Temp {turn.get('temperature', 0.65):.2f} | "
            f"Top-K {turn.get('top_k', 0) or 'Off'} | Rep {turn.get('repetition_penalty', 1.0):.2f}"
        )
        lines.append("")
    return "\n".join(lines)


# ==========================================
# STREAMLIT CACHED WRAPPERS (1.0 & 2.0 ISOLATED)
# ==========================================

@st.cache_data(show_spinner=False)
def cached_load_vocabularies() -> tuple[dict[str, int], dict[int, str]]:
    """Streamlit-cached loader strictly for Version 1.0 65-character vocabulary."""
    return load_vocabularies()


@st.cache_resource(show_spinner="Loading Version 1.0 model...")
def cached_load_model(model_name: str) -> tf.keras.Model:
    """Streamlit-cached loader strictly for Version 1.0 (LSTM_best.keras / GRU_best.keras)."""
    model = load_trained_model(model_name)
    warmup_compiled_model(model)
    return model


@st.cache_data(show_spinner=False)
def cached_load_enhanced_vocabularies() -> tuple[dict[str, int], dict[int, str]]:
    """Streamlit-cached loader strictly for Version 2.0 96-character vocabulary."""
    return load_enhanced_vocabularies()


@st.cache_resource(show_spinner="Loading Version 2.0 enhanced model...")
def cached_load_enhanced_model(model_name: str) -> tf.keras.Model:
    """Streamlit-cached loader strictly for Version 2.0 (lstm_enhanced.keras / gru_enhanced.keras)."""
    model = load_enhanced_model(model_name)
    warmup_enhanced_model(model)
    return model


def get_model_version_spec(version_label: str) -> ModelVersionSpec:
    """Validate and return immutable spec for 'LSTM 1.0', 'GRU 1.0', 'LSTM 2.0', or 'GRU 2.0'."""
    if not isinstance(version_label, str):
        raise ValueError(f"Model version must be a string, got {type(version_label).__name__}.")
    cleaned = " ".join(version_label.strip().split())
    for key, spec in MODEL_VERSION_SPECS.items():
        if cleaned.upper() == key.upper():
            return spec
    raise ValueError(
        f"Unsupported model version {version_label!r}. Expected one of {ALL_MODEL_VERSIONS}."
    )


def load_vocabularies_for_version(version_label: str) -> tuple[dict[str, int], dict[int, str]]:
    """Load vocabulary strictly matching model generation ('1.0' -> 65, '2.0' -> 96)."""
    spec = get_model_version_spec(version_label)
    if spec.generation == "1.0":
        return load_vocabularies()
    return load_enhanced_vocabularies()


def cached_load_vocabularies_for_version(version_label: str) -> tuple[dict[str, int], dict[int, str]]:
    """Cached vocabulary lookup keeping Version 1.0 and Version 2.0 strictly isolated."""
    spec = get_model_version_spec(version_label)
    if spec.generation == "1.0":
        return cached_load_vocabularies()
    return cached_load_enhanced_vocabularies()


def load_model_for_version(version_label: str) -> tf.keras.Model:
    """Independently load uncached checkpoint for any of the four model versions."""
    spec = get_model_version_spec(version_label)
    if spec.generation == "1.0":
        return load_trained_model(spec.architecture)
    return load_enhanced_model(spec.architecture)


def cached_load_model_for_version(version_label: str) -> tf.keras.Model:
    """Cached model lookup keeping Version 1.0 and Version 2.0 caches independent."""
    spec = get_model_version_spec(version_label)
    if spec.generation == "1.0":
        return cached_load_model(spec.architecture)
    return cached_load_enhanced_model(spec.architecture)


def validate_prompt_per_model_version(
    prompt_text: str,
    version_labels: list[str] | tuple[str, ...],
    *,
    use_streamlit_cache: bool = True,
) -> MixedPromptValidationResult:
    """Independently validate a prompt against every selected model version's own vocabulary.

    Never strips, replaces, or transforms unsupported characters (aside from \\r\\n -> \\n).
    Eligible models proceed even if another selected model generation rejects characters.
    """
    ordered_versions = [
        get_model_version_spec(v).version_label
        for v in dict.fromkeys(version_labels)
    ]
    if not ordered_versions:
        raise ValueError("Select at least one model version.")

    normalized = normalize_prompt(prompt_text) if isinstance(prompt_text, str) else ""
    eligible_versions: list[str] = []
    skipped_models: list[SkippedModelInfo] = []
    per_model_results: dict[str, Any] = {}

    for ver in ordered_versions:
        spec = get_model_version_spec(ver)
        if use_streamlit_cache:
            c2i, _ = cached_load_vocabularies_for_version(ver)
        else:
            c2i, _ = load_vocabularies_for_version(ver)

        if spec.generation == "1.0":
            res = validate_prompt(prompt_text, c2i)
        else:
            res = validate_enhanced_prompt(
                prompt_text,
                c2i,
                sequence_length=spec.sequence_length,
            )

        per_model_results[ver] = res
        if res.is_valid:
            eligible_versions.append(ver)
        else:
            if res.unsupported_chars:
                bad = ", ".join(_format_unsupported_char(c) for c in res.unsupported_chars)
                reason = (
                    f"{spec.version_label} ({spec.checkpoint_name}, {spec.vocab_size}-char vocab) "
                    f"skipped — unsupported character(s): {bad}."
                )
            else:
                reason = f"{spec.version_label}: {res.error_message}"
            skipped_models.append(
                SkippedModelInfo(
                    version_label=spec.version_label,
                    checkpoint_name=spec.checkpoint_name,
                    vocab_size=spec.vocab_size,
                    unsupported_chars=list(res.unsupported_chars),
                    reason=reason,
                )
            )

    has_any_valid = len(eligible_versions) > 0
    all_valid = has_any_valid and len(skipped_models) == 0

    if eligible_versions:
        active_seq_len = max(get_model_version_spec(v).sequence_length for v in eligible_versions)
        summary_error_message = None
    else:
        active_seq_len = max(get_model_version_spec(v).sequence_length for v in ordered_versions)
        if len(ordered_versions) == 1:
            summary_error_message = per_model_results[ordered_versions[0]].error_message
        elif not isinstance(prompt_text, str) or not normalized or not normalized.strip():
            summary_error_message = "Prompt cannot be empty or contain only whitespace."
        else:
            details = "\n".join(f"- {s.reason}" for s in skipped_models)
            summary_error_message = (
                "No selected model supports all characters in this prompt:\n" + details
            )

    return MixedPromptValidationResult(
        normalized_prompt=normalized,
        eligible_versions=eligible_versions,
        skipped_models=skipped_models,
        per_model_results=per_model_results,
        has_any_valid=has_any_valid,
        all_valid=all_valid,
        active_sequence_length=active_seq_len,
        summary_error_message=summary_error_message,
    )


def validate_prompt_for_versions(
    prompt_text: str,
    version_labels: list[str] | tuple[str, ...],
) -> tuple[PromptValidationResult | EnhancedPromptValidation, int]:
    """Compatibility wrapper requiring all passed versions to support the prompt."""
    mixed = validate_prompt_per_model_version(prompt_text, version_labels)
    ordered_versions = [get_model_version_spec(v).version_label for v in dict.fromkeys(version_labels)]
    strict_seq_len = min(get_model_version_spec(v).sequence_length for v in ordered_versions)
    if mixed.all_valid:
        first_res = mixed.per_model_results[ordered_versions[0]]
        return first_res, strict_seq_len

    first_skipped = mixed.skipped_models[0]
    first_res = mixed.per_model_results[first_skipped.version_label]
    if len(ordered_versions) == 1:
        return first_res, strict_seq_len

    err_msg = mixed.summary_error_message or "; ".join(s.reason for s in mixed.skipped_models)
    return (
        PromptValidationResult(
            is_valid=False,
            normalized_prompt=mixed.normalized_prompt,
            unsupported_chars=first_skipped.unsupported_chars,
            error_message=err_msg,
            char_count=len(mixed.normalized_prompt),
            is_short_prompt=len(mixed.normalized_prompt) < strict_seq_len,
            padding_chars_needed=max(0, strict_seq_len - len(mixed.normalized_prompt)),
            truncated_chars=max(0, len(mixed.normalized_prompt) - strict_seq_len),
        ),
        strict_seq_len,
    )


def run_generation_batch_for_versions(
    *,
    version_labels: list[str] | tuple[str, ...],
    prompt_text: str,
    num_chars: int = DEFAULT_GEN_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop_on_sentence_end: bool = False,
    random_seed: int | None = None,
    use_seed: bool = False,
    use_streamlit_cache: bool = False,
) -> dict[str, Any]:
    """Validate independently and execute only eligible models without modifying prompt chars."""
    mixed = validate_prompt_per_model_version(
        prompt_text,
        version_labels,
        use_streamlit_cache=use_streamlit_cache,
    )
    if not mixed.has_any_valid:
        raise ValueError(mixed.summary_error_message or "No selected model supports this prompt.")

    outputs: dict[str, GenerationResult] = {}
    has_v2 = any(get_model_version_spec(v).generation == "2.0" for v in mixed.eligible_versions)

    for ver in mixed.eligible_versions:
        spec = get_model_version_spec(ver)
        outputs[ver] = generate_for_model_version(
            ver,
            prompt_text=prompt_text,
            num_chars=num_chars,
            temperature=temperature,
            top_k=top_k if spec.generation == "2.0" else 0,
            repetition_penalty=repetition_penalty if spec.generation == "2.0" else 1.0,
            stop_on_sentence_end=stop_on_sentence_end if spec.generation == "2.0" else False,
            random_seed=random_seed,
            use_seed=use_seed,
            use_streamlit_cache=use_streamlit_cache,
        )

    skipped_payload = [
        {
            "version_label": s.version_label,
            "checkpoint_name": s.checkpoint_name,
            "vocab_size": s.vocab_size,
            "unsupported_chars": list(s.unsupported_chars),
            "reason": s.reason,
        }
        for s in mixed.skipped_models
    ]

    return {
        "requested_versions": [get_model_version_spec(v).version_label for v in dict.fromkeys(version_labels)],
        "versions": list(mixed.eligible_versions),
        "skipped": skipped_payload,
        "prompt": mixed.normalized_prompt,
        "num_chars": int(num_chars),
        "temperature": float(temperature),
        "top_k": int(top_k) if has_v2 else 0,
        "repetition_penalty": float(repetition_penalty) if has_v2 else 1.0,
        "random_seed": int(random_seed) if (use_seed and random_seed is not None) else None,
        "outputs": outputs,
    }


def generate_text_enhanced_for_ui(
    model: tf.keras.Model,
    model_name: str,
    seed_text: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    *,
    num_chars: int = DEFAULT_GEN_LENGTH,
    temperature: float = DEFAULT_ENHANCED_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop_on_sentence_end: bool = False,
    random_seed: int | None = None,
    use_seed: bool = False,
    model_version: str = "",
) -> GenerationResult:
    """Adapter mapping EnhancedGenerationResult cleanly onto GenerationResult for UI sharing."""
    enh: EnhancedGenerationResult = generate_enhanced_text(
        model=model,
        model_name=model_name,
        seed_text=seed_text,
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        num_chars=num_chars,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        stop_on_sentence_end=stop_on_sentence_end,
        random_seed=random_seed,
        use_seed=use_seed,
    )
    resolved_ver = model_version or f"{enh.model_name} 2.0"
    return GenerationResult(
        model_name=enh.model_name,
        checkpoint_name=enh.checkpoint_name,
        prompt=enh.prompt,
        full_text=enh.full_text,
        continuation=enh.continuation,
        num_chars_requested=enh.num_chars_requested,
        num_chars_generated=enh.num_chars_generated,
        temperature=enh.temperature,
        random_seed=enh.random_seed,
        elapsed_seconds=enh.elapsed_seconds,
        chars_per_second=enh.chars_per_second,
        metrics=enh.metrics,
        engine_used=enh.engine_used,
        top_k=enh.top_k,
        repetition_penalty=enh.repetition_penalty,
        model_variant="Enhanced (2.0)",
        stop_reason=enh.stop_reason,
        model_version=resolved_ver,
    )


def generate_for_model_version(
    version_label: str,
    *,
    prompt_text: str,
    num_chars: int = DEFAULT_GEN_LENGTH,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    stop_on_sentence_end: bool = False,
    random_seed: int | None = None,
    use_seed: bool = False,
    use_streamlit_cache: bool = True,
) -> GenerationResult:
    """Execute isolated text generation for 'LSTM 1.0', 'GRU 1.0', 'LSTM 2.0', or 'GRU 2.0'."""
    spec = get_model_version_spec(version_label)
    if use_streamlit_cache:
        c2i, i2c = cached_load_vocabularies_for_version(spec.version_label)
        model = cached_load_model_for_version(spec.version_label)
    else:
        c2i, i2c = load_vocabularies_for_version(spec.version_label)
        model = load_model_for_version(spec.version_label)

    if spec.generation == "1.0":
        res = generate_text_with_fallback(
            model=model,
            model_name=spec.architecture,
            seed_text=prompt_text,
            char_to_id=c2i,
            id_to_char=i2c,
            num_chars=num_chars,
            temperature=temperature,
            random_seed=random_seed,
            use_seed=use_seed,
        )
        return GenerationResult(
            model_name=res.model_name,
            checkpoint_name=res.checkpoint_name,
            prompt=res.prompt,
            full_text=res.full_text,
            continuation=res.continuation,
            num_chars_requested=res.num_chars_requested,
            num_chars_generated=res.num_chars_generated,
            temperature=res.temperature,
            random_seed=res.random_seed,
            elapsed_seconds=res.elapsed_seconds,
            chars_per_second=res.chars_per_second,
            metrics=res.metrics,
            engine_used=res.engine_used,
            top_k=0,
            repetition_penalty=1.0,
            model_variant="Original (1.0)",
            stop_reason="max_length",
            model_version=spec.version_label,
        )

    return generate_text_enhanced_for_ui(
        model=model,
        model_name=spec.architecture,
        seed_text=prompt_text,
        char_to_id=c2i,
        id_to_char=i2c,
        num_chars=num_chars,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        stop_on_sentence_end=stop_on_sentence_end,
        random_seed=random_seed,
        use_seed=use_seed,
        model_version=spec.version_label,
    )


@st.cache_data(show_spinner=False)
def cached_load_evaluation_bundle() -> dict[str, Any]:
    """Streamlit-cached loader for all evaluation metrics, histories, and graphs."""
    return load_evaluation_bundle()


@st.cache_data(show_spinner=False)
def cached_load_stage4_evaluation_bundle() -> dict[str, Any]:
    """Streamlit-cached loader for Stage 4 four-model evaluation deliverables."""
    return load_stage4_evaluation_bundle()


@st.cache_data(show_spinner=False)
def cached_load_stage4_report_texts() -> dict[str, str]:
    """Streamlit-cached loader for committed Stage 4 Markdown report files."""
    return load_stage4_report_texts()


@st.cache_data(show_spinner=False)
def cached_load_project_dataset_catalog() -> dict[str, Any]:
    """Streamlit-cached loader for verified Version 1.0 and 2.0 dataset manifests."""
    return load_project_dataset_catalog()


def check_constants_alignment() -> bool:
    """Verify helper constants match src/model_factory and src/evaluation constants."""
    return (
        VOCAB_SIZE == EVAL_VOCAB_SIZE
        and SEQUENCE_LENGTH == EVAL_SEQUENCE_LENGTH
        and SEQUENCE_LENGTH == GEN_SEQUENCE_LENGTH
    )
