"""Vocabulary-aware enhanced generation and multi-turn conversation engine.

Supports the Colab-trained character-level Enhanced LSTM (156,256 params) and
Enhanced GRU (123,744 params) checkpoints built for:
- Expanded 96-character vocabulary (`data/processed_enhanced/char_to_id.json`)
- Sequence length 160 (`(None, 160) -> (None, 160, 96)`)
- Temperature, Top-K filtering, repetition control, sentence termination, and
  `USER:` / `ASSISTANT:` conversational formatting with turn-boundary stopping.

Original baseline checkpoints (`models/LSTM_best.keras`, `GRU_best.keras`) and
`src/generation.py` remain completely untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any
import weakref

import numpy as np
import tensorflow as tf

from src.evaluation import evaluate_generated_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENHANCED_DATA_DIR = PROJECT_ROOT / "data" / "processed_enhanced"
ENHANCED_CHAR_TO_ID_PATH = ENHANCED_DATA_DIR / "char_to_id.json"
ENHANCED_ID_TO_CHAR_PATH = ENHANCED_DATA_DIR / "id_to_char.json"

MODELS_DIR = PROJECT_ROOT / "models"
ENHANCED_MODEL_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "lstm_enhanced.keras",
    "GRU": MODELS_DIR / "gru_enhanced.keras",
}
ENHANCED_HISTORY_PATHS: dict[str, Path] = {
    "LSTM": MODELS_DIR / "lstm_enhanced_history.json",
    "GRU": MODELS_DIR / "gru_enhanced_history.json",
}

ENHANCED_VOCAB_SIZE = 96
ENHANCED_SEQUENCE_LENGTH = 160

MIN_GEN_LENGTH = 50
DEFAULT_GEN_LENGTH = 200
MAX_GEN_LENGTH = 500
STEP_GEN_LENGTH = 50

MIN_CHAT_LENGTH = 40
DEFAULT_CHAT_LENGTH = 180
MAX_CHAT_LENGTH = 400

MIN_TEMPERATURE = 0.2
DEFAULT_ENHANCED_TEMPERATURE = 0.7
DEFAULT_CHAT_TEMPERATURE = 0.65
MAX_TEMPERATURE = 1.5
STEP_TEMPERATURE = 0.1

MIN_TOP_K = 0
DEFAULT_TOP_K = 12
DEFAULT_CHAT_TOP_K = 10
MAX_TOP_K = ENHANCED_VOCAB_SIZE

MIN_REPETITION_PENALTY = 1.0
DEFAULT_REPETITION_PENALTY = 1.15
DEFAULT_CHAT_REPETITION_PENALTY = 1.20
MAX_REPETITION_PENALTY = 2.0
DEFAULT_REPETITION_WINDOW = 24

DEFAULT_RANDOM_SEED = 42
MAX_RANDOM_SEED = 2**31 - 1

USER_PREFIX = "USER:"
ASSISTANT_PREFIX = "ASSISTANT:"

_STOP_MARKERS: tuple[str, ...] = (
    "\nUSER:",
    "\n\nUSER:",
    "\nUser:",
    "\nASSISTANT:",
)

ENHANCED_PRESET_PROMPTS: dict[str, str] = {
    "Modern Science Explainer": (
        "In 2026, machine learning models help scientists analyze patterns across "
        "large datasets because "
    ),
    "Creative Short Story": (
        "Once upon a time, a curious boy named Leo opened the old wooden box "
        "in the attic and found "
    ),
    "Dialogue Opening": (
        "USER: Can you explain why the sky looks blue during the day?\n"
        "ASSISTANT: "
    ),
    "Shakespeare Verse": "First Citizen:\nBefore we proceed any further, hear me speak.",
}

CHAT_STARTER_PROMPTS: dict[str, str] = {
    "Greeting": "Hello! How are you doing today?",
    "Machine Learning": "What is machine learning in simple words?",
    "Short Story": "Tell me a short story about a brave little fox.",
    "Study Tip": "Can you share one simple tip to stay focused while studying?",
}


@dataclass(frozen=True)
class EnhancedPromptValidation:
    """Validation outcome and 160-character window metadata for expanded-vocab text."""

    is_valid: bool
    normalized_prompt: str
    unsupported_chars: list[str]
    error_message: str | None
    char_count: int
    is_short_prompt: bool
    padding_chars_needed: int
    truncated_chars: int


@dataclass(frozen=True)
class EnhancedGenerationResult:
    """Structured result and diagnostics from enhanced text generation."""

    model_name: str
    checkpoint_name: str
    prompt: str
    full_text: str
    continuation: str
    num_chars_requested: int
    num_chars_generated: int
    temperature: float
    top_k: int
    repetition_penalty: float
    stop_reason: str
    random_seed: int | None
    elapsed_seconds: float
    chars_per_second: float
    metrics: dict[str, Any]
    engine_used: str


@dataclass(frozen=True)
class ChatTurnResult:
    """Structured response metadata produced by generate_chat_reply()."""

    model_name: str
    checkpoint_name: str
    user_message: str
    reply: str
    formatted_context: str
    context_chars_used: int
    turns_included: int
    turns_dropped: int
    num_chars_generated: int
    temperature: float
    top_k: int
    repetition_penalty: float
    stop_reason: str
    random_seed: int | None
    elapsed_seconds: float
    chars_per_second: float
    engine_used: str


def normalize_input_text(text: str) -> str:
    """Normalize Windows CRLF line endings to LF without stripping or altering content."""
    if not isinstance(text, str):
        raise ValueError(f"Input text must be a string, got {type(text).__name__}.")
    return text.replace("\r\n", "\n")


def _format_unsupported_char(ch: str) -> str:
    special_names = {"\r": "\\r (carriage return)", "\t": "\\t (tab)"}
    return special_names.get(ch, repr(ch))


def load_enhanced_vocabularies(
    char_to_id_path: Path = ENHANCED_CHAR_TO_ID_PATH,
    id_to_char_path: Path = ENHANCED_ID_TO_CHAR_PATH,
) -> tuple[dict[str, int], dict[int, str]]:
    """Load and verify the expanded 96-character vocabulary mappings."""
    c2i_path = Path(char_to_id_path)
    i2c_path = Path(id_to_char_path)
    if not c2i_path.is_file():
        raise FileNotFoundError(f"Enhanced char_to_id mapping not found: {c2i_path}")
    if not i2c_path.is_file():
        raise FileNotFoundError(f"Enhanced id_to_char mapping not found: {i2c_path}")

    with open(c2i_path, "r", encoding="utf-8") as fh:
        raw_c2i = json.load(fh)
    with open(i2c_path, "r", encoding="utf-8") as fh:
        raw_i2c = json.load(fh)

    char_to_id = {str(k): int(v) for k, v in raw_c2i.items()}
    id_to_char = {int(k): str(v) for k, v in raw_i2c.items()}

    if len(char_to_id) != ENHANCED_VOCAB_SIZE or len(id_to_char) != ENHANCED_VOCAB_SIZE:
        raise ValueError(
            f"Expected enhanced vocab size {ENHANCED_VOCAB_SIZE}, got "
            f"char_to_id={len(char_to_id)}, id_to_char={len(id_to_char)}."
        )
    expected_ids = set(range(ENHANCED_VOCAB_SIZE))
    if set(char_to_id.values()) != expected_ids or set(id_to_char.keys()) != expected_ids:
        raise ValueError("Enhanced vocabulary IDs must form contiguous integers 0..95.")
    for ch, idx in char_to_id.items():
        if id_to_char.get(idx) != ch:
            raise ValueError(f"Vocabulary inverse mismatch at {ch!r} <-> {idx}.")
    if " " not in char_to_id:
        raise ValueError("Enhanced vocabulary missing space character ' ' required for padding.")
    return char_to_id, id_to_char


def validate_enhanced_model_name(model_name: str) -> str:
    """Validate and normalize enhanced model identifier ('LSTM' or 'GRU')."""
    if not isinstance(model_name, str):
        raise ValueError("Model name must be a string ('LSTM' or 'GRU').")
    cleaned = model_name.strip().upper()
    if cleaned not in ENHANCED_MODEL_PATHS:
        raise ValueError(f"Unsupported model name {model_name!r}. Expected 'LSTM' or 'GRU'.")
    return cleaned


def validate_enhanced_generation_params(
    *,
    num_chars: Any,
    temperature: Any,
    top_k: Any = DEFAULT_TOP_K,
    repetition_penalty: Any = DEFAULT_REPETITION_PENALTY,
    random_seed: Any = None,
    use_seed: bool = False,
    min_len: int = MIN_GEN_LENGTH,
    max_len: int = MAX_GEN_LENGTH,
    vocab_size: int = ENHANCED_VOCAB_SIZE,
) -> tuple[int, float, int, float, int | None]:
    """Validate generation length, temperature, top-k, repetition penalty, and seed."""
    if isinstance(num_chars, bool) or not isinstance(num_chars, int):
        raise ValueError(f"Generation length must be an integer between {min_len} and {max_len}.")
    if num_chars < min_len or num_chars > max_len:
        raise ValueError(f"Generation length ({num_chars}) must be between {min_len} and {max_len}.")

    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f"Temperature must be a number between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}.")
    temp_val = float(temperature)
    if not math.isfinite(temp_val) or temp_val < MIN_TEMPERATURE - 1e-9 or temp_val > MAX_TEMPERATURE + 1e-9:
        raise ValueError(f"Temperature ({temp_val}) must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}.")
    valid_temp = round(min(max(temp_val, MIN_TEMPERATURE), MAX_TEMPERATURE), 4)

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError(f"Top-K must be an integer between 0 and {vocab_size}.")
    if top_k < 0 or top_k > vocab_size:
        raise ValueError(f"Top-K ({top_k}) must be between 0 (disabled) and {vocab_size}.")

    if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)):
        raise ValueError(
            f"Repetition penalty must be between {MIN_REPETITION_PENALTY} and {MAX_REPETITION_PENALTY}."
        )
    rep_val = float(repetition_penalty)
    if (
        not math.isfinite(rep_val)
        or rep_val < MIN_REPETITION_PENALTY - 1e-9
        or rep_val > MAX_REPETITION_PENALTY + 1e-9
    ):
        raise ValueError(
            f"Repetition penalty ({rep_val}) must be between {MIN_REPETITION_PENALTY} and {MAX_REPETITION_PENALTY}."
        )
    valid_rep = round(min(max(rep_val, MIN_REPETITION_PENALTY), MAX_REPETITION_PENALTY), 4)

    valid_seed: int | None
    if not use_seed and random_seed is None:
        valid_seed = None
    else:
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise ValueError("Random seed must be a non-negative integer.")
        if random_seed < 0 or random_seed > MAX_RANDOM_SEED:
            raise ValueError(f"Random seed must be between 0 and {MAX_RANDOM_SEED}.")
        valid_seed = random_seed

    return int(num_chars), valid_temp, int(top_k), valid_rep, valid_seed


def validate_enhanced_prompt(
    text: str,
    char_to_id: dict[str, int],
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> EnhancedPromptValidation:
    """Validate text against the expanded vocabulary without silently removing characters."""
    if not isinstance(text, str):
        return EnhancedPromptValidation(
            is_valid=False,
            normalized_prompt="",
            unsupported_chars=[],
            error_message="Input text must be a string.",
            char_count=0,
            is_short_prompt=True,
            padding_chars_needed=sequence_length,
            truncated_chars=0,
        )

    normalized = normalize_input_text(text)
    char_count = len(normalized)

    if not normalized or not normalized.strip():
        return EnhancedPromptValidation(
            is_valid=False,
            normalized_prompt=normalized,
            unsupported_chars=[],
            error_message="Prompt cannot be empty or contain only whitespace.",
            char_count=char_count,
            is_short_prompt=True,
            padding_chars_needed=max(0, sequence_length - char_count),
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
        return EnhancedPromptValidation(
            is_valid=False,
            normalized_prompt=normalized,
            unsupported_chars=unsupported,
            error_message=(
                f"Unsupported character(s) found: {formatted}. "
                "The enhanced model supports printable ASCII characters (A-Z, a-z, 0-9, "
                "standard punctuation, space, and newline)."
            ),
            char_count=char_count,
            is_short_prompt=char_count < sequence_length,
            padding_chars_needed=max(0, sequence_length - char_count),
            truncated_chars=max(0, char_count - sequence_length),
        )

    return EnhancedPromptValidation(
        is_valid=True,
        normalized_prompt=normalized,
        unsupported_chars=[],
        error_message=None,
        char_count=char_count,
        is_short_prompt=char_count < sequence_length,
        padding_chars_needed=max(0, sequence_length - char_count),
        truncated_chars=max(0, char_count - sequence_length),
    )


def require_valid_enhanced_prompt(
    text: str,
    char_to_id: dict[str, int],
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> EnhancedPromptValidation:
    """Validate text and raise ValueError on invalid/empty/unsupported input."""
    res = validate_enhanced_prompt(text, char_to_id, sequence_length=sequence_length)
    if not res.is_valid:
        raise ValueError(res.error_message or "Invalid input prompt.")
    return res


def encode_enhanced_text(text: str, char_to_id: dict[str, int]) -> list[int]:
    """Encode normalized string into integer IDs; raises ValueError on unsupported characters."""
    normalized = normalize_input_text(text)
    bad = [ch for ch in normalized if ch not in char_to_id]
    if bad:
        unique_bad = ", ".join(_format_unsupported_char(ch) for ch in dict.fromkeys(bad))
        raise ValueError(f"Unsupported character(s) in input: {unique_bad}.")
    return [char_to_id[ch] for ch in normalized]


def decode_enhanced_ids(ids: list[int] | np.ndarray, id_to_char: dict[int, str]) -> str:
    """Decode sequence of integer IDs back into characters cleanly."""
    norm_i2c = {int(k): str(v) for k, v in id_to_char.items()}
    chars: list[str] = []
    for raw_idx in ids:
        idx = int(raw_idx)
        if idx not in norm_i2c:
            raise ValueError(f"Unknown token ID encountered during decoding: {idx}.")
        chars.append(norm_i2c[idx])
    return "".join(chars)


def prepare_enhanced_input_ids(
    normalized_text: str,
    char_to_id: dict[str, int],
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> list[int]:
    """Encode and left-pad with spaces or left-truncate to fixed sequence_length (160)."""
    if " " not in char_to_id:
        raise ValueError("Space character ' ' required in vocabulary for padding.")
    encoded = encode_enhanced_text(normalized_text, char_to_id)
    window = encoded[-sequence_length:]
    if len(window) < sequence_length:
        window = [char_to_id[" "]] * (sequence_length - len(window)) + window
    return window


def load_enhanced_model(
    model_name: str,
    *,
    vocab_size: int = ENHANCED_VOCAB_SIZE,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> tf.keras.Model:
    """Load an enhanced checkpoint (compile=False) and verify its (None, 160, 96) contract."""
    canonical = validate_enhanced_model_name(model_name)
    model_path = ENHANCED_MODEL_PATHS[canonical]
    if not model_path.is_file():
        raise FileNotFoundError(f"Enhanced {canonical} checkpoint not found: {model_path}")

    model = tf.keras.models.load_model(str(model_path), compile=False)
    expected_in = (None, sequence_length)
    expected_out = (None, sequence_length, vocab_size)
    if tuple(model.input_shape) != expected_in:
        raise ValueError(
            f"Enhanced {canonical} input_shape mismatch: expected {expected_in}, got {model.input_shape}."
        )
    if tuple(model.output_shape) != expected_out:
        raise ValueError(
            f"Enhanced {canonical} output_shape mismatch: expected {expected_out}, got {model.output_shape}."
        )
    return model


_ENHANCED_COMPILED_CACHE: weakref.WeakKeyDictionary[tf.keras.Model, Any] = (
    weakref.WeakKeyDictionary()
)


def get_enhanced_compiled_step(
    model: tf.keras.Model,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
):
    """Return cached @tf.function single-step predictor for a (1, 160) enhanced model."""
    cached = _ENHANCED_COMPILED_CACHE.get(model)
    if cached is not None:
        return cached

    @tf.function(
        input_signature=[tf.TensorSpec(shape=(1, sequence_length), dtype=tf.int32)],
        reduce_retracing=True,
    )
    def _step(window: tf.Tensor) -> tf.Tensor:
        return model(window, training=False)[:, -1, :]

    _ENHANCED_COMPILED_CACHE[model] = _step
    return _step


def warmup_enhanced_model(
    model: tf.keras.Model,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> None:
    """Warm up traced prediction graph once on startup/load."""
    step_fn = get_enhanced_compiled_step(model, sequence_length=sequence_length)
    _ = step_fn(tf.zeros((1, sequence_length), dtype=tf.int32))


def apply_repetition_penalty_to_logits(
    logits: np.ndarray,
    recent_ids: list[int],
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    window: int = DEFAULT_REPETITION_WINDOW,
) -> np.ndarray:
    """Dampen logits of recently emitted characters plus immediate 3-gram repeat loops."""
    if repetition_penalty <= 1.0 or not recent_ids:
        return np.array(logits, dtype=np.float32, copy=True)

    adjusted = np.array(logits, dtype=np.float32, copy=True)
    lookback = recent_ids[-window:] if window > 0 else recent_ids

    for tok_id in set(lookback):
        if 0 <= tok_id < len(adjusted):
            val = float(adjusted[tok_id])
            adjusted[tok_id] = val / repetition_penalty if val > 0.0 else val * repetition_penalty

    # Extra gentle penalty if a 4-character trailing pattern already repeats consecutively.
    if len(recent_ids) >= 6:
        tail = recent_ids[-3:]
        search_area = recent_ids[:-1]
        for idx in range(len(search_area) - 3):
            if search_area[idx : idx + 3] == tail:
                next_candidate = search_area[idx + 3]
                if 0 <= next_candidate < len(adjusted):
                    val = float(adjusted[next_candidate])
                    extra = 1.0 + (repetition_penalty - 1.0) * 1.5
                    adjusted[next_candidate] = val / extra if val > 0.0 else val * extra

    return adjusted


def apply_top_k_to_logits(logits: np.ndarray, top_k: int) -> np.ndarray:
    """Keep only the top_k highest logits (if 1 <= top_k < vocab_size); mask the rest."""
    arr = np.array(logits, dtype=np.float32, copy=True)
    if top_k <= 0 or top_k >= len(arr):
        return arr

    # Partition efficiently so only top_k largest logits remain unmasked.
    kth_threshold = np.partition(arr, -top_k)[-top_k]
    arr[arr < kth_threshold] = -1e9
    return arr


def sample_next_token_id(
    logits: np.ndarray,
    *,
    temperature: float,
    top_k: int = DEFAULT_TOP_K,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    recent_ids: list[int] | None = None,
) -> int:
    """Sample next character ID using repetition control, temperature, and Top-K masking."""
    penalized = apply_repetition_penalty_to_logits(
        logits,
        recent_ids or [],
        repetition_penalty=repetition_penalty,
    )
    scaled = penalized / np.float32(temperature)
    filtered = apply_top_k_to_logits(scaled, top_k=top_k)
    if top_k == 1:
        return int(np.argmax(filtered))
    return int(
        tf.random.categorical(
            tf.expand_dims(tf.convert_to_tensor(filtered, dtype=tf.float32), axis=0),
            num_samples=1,
        )[0, 0].numpy()
    )


def _should_stop_sentence(
    generated_text: str,
    min_chars: int,
) -> bool:
    """Detect natural sentence termination (., !, ? followed by whitespace) after min_chars."""
    if len(generated_text) < min_chars or len(generated_text) < 2:
        return False
    return generated_text[-1] in (" ", "\n") and generated_text[-2] in (".", "!", "?")


def _trim_stop_marker(text: str) -> tuple[str, str | None]:
    """Return text truncated before earliest conversation turn marker if present."""
    earliest_idx: int | None = None
    matched_marker: str | None = None
    for marker in _STOP_MARKERS:
        idx = text.find(marker)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
            matched_marker = marker
    if earliest_idx is not None:
        return text[:earliest_idx], matched_marker
    return text, None


def get_enhanced_preset_prompts(
    char_to_id: dict[str, int] | None = None,
) -> dict[str, str]:
    """Return modern English & Shakespeare starter prompts validated against vocab."""
    if char_to_id is not None:
        for prompt in ENHANCED_PRESET_PROMPTS.values():
            require_valid_enhanced_prompt(prompt, char_to_id)
    return dict(ENHANCED_PRESET_PROMPTS)


def get_chat_starter_prompts(
    char_to_id: dict[str, int] | None = None,
) -> dict[str, str]:
    """Return conversational starter prompts validated against the enhanced vocab."""
    if char_to_id is not None:
        for msg in CHAT_STARTER_PROMPTS.values():
            require_valid_enhanced_prompt(msg, char_to_id)
    return dict(CHAT_STARTER_PROMPTS)


def generate_enhanced_text(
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
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> EnhancedGenerationResult:
    """Autoregressively generate text from an enhanced LSTM or GRU model."""
    canonical_name = validate_enhanced_model_name(model_name)
    valid_len, valid_temp, valid_top_k, valid_rep, valid_seed = validate_enhanced_generation_params(
        num_chars=num_chars,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        random_seed=random_seed,
        use_seed=use_seed,
        vocab_size=len(char_to_id),
    )
    prompt_info = require_valid_enhanced_prompt(seed_text, char_to_id, sequence_length=sequence_length)
    norm_i2c = {int(k): str(v) for k, v in id_to_char.items()}
    input_ids = prepare_enhanced_input_ids(
        prompt_info.normalized_prompt,
        char_to_id,
        sequence_length=sequence_length,
    )

    use_compiled = True
    try:
        step_fn = get_enhanced_compiled_step(model, sequence_length=sequence_length)
    except Exception:
        use_compiled = False

    if valid_seed is not None:
        tf.random.set_seed(valid_seed)

    generated_chars: list[str] = []
    recent_generated_ids: list[int] = list(encode_enhanced_text(prompt_info.normalized_prompt, char_to_id)[-DEFAULT_REPETITION_WINDOW:])
    stop_reason = "max_length"
    min_sentence_chars = max(40, valid_len // 2)

    t0 = time.perf_counter()
    for _ in range(valid_len):
        window_list = input_ids[-sequence_length:]
        if use_compiled:
            try:
                logits = step_fn(tf.constant([window_list], dtype=tf.int32))[0].numpy()
                engine_used = "enhanced_compiled_tf_function"
            except Exception:
                use_compiled = False
                logits = model(np.array([window_list], dtype=np.int32), training=False)[0, -1, :].numpy()
                engine_used = "enhanced_baseline_fallback"
        else:
            logits = model(np.array([window_list], dtype=np.int32), training=False)[0, -1, :].numpy()
            engine_used = "enhanced_baseline_fallback"

        next_id = sample_next_token_id(
            logits,
            temperature=valid_temp,
            top_k=valid_top_k,
            repetition_penalty=valid_rep,
            recent_ids=recent_generated_ids,
        )
        next_char = norm_i2c[next_id]
        generated_chars.append(next_char)
        input_ids.append(next_id)
        recent_generated_ids.append(next_id)

        if stop_on_sentence_end and _should_stop_sentence("".join(generated_chars), min_sentence_chars):
            # Drop the trailing whitespace character right after terminal punctuation.
            generated_chars.pop()
            stop_reason = "sentence_end"
            break
    else:
        engine_used = "enhanced_compiled_tf_function" if use_compiled else "enhanced_baseline_fallback"

    elapsed = time.perf_counter() - t0
    continuation = "".join(generated_chars)
    full_text = prompt_info.normalized_prompt + continuation
    metrics = evaluate_generated_text(
        continuation_text=continuation,
        reference_vocab=set(char_to_id.keys()),
    )
    cps = (len(continuation) / elapsed) if elapsed > 0 else 0.0

    return EnhancedGenerationResult(
        model_name=canonical_name,
        checkpoint_name=ENHANCED_MODEL_PATHS[canonical_name].name,
        prompt=prompt_info.normalized_prompt,
        full_text=full_text,
        continuation=continuation,
        num_chars_requested=valid_len,
        num_chars_generated=len(continuation),
        temperature=valid_temp,
        top_k=valid_top_k,
        repetition_penalty=valid_rep,
        stop_reason=stop_reason,
        random_seed=valid_seed,
        elapsed_seconds=elapsed,
        chars_per_second=cps,
        metrics=metrics,
        engine_used=engine_used,
    )


def format_conversation_context(
    history_turns: list[tuple[str, str]],
    latest_user_message: str,
    *,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> tuple[str, int, int]:
    """Build OpenAssistant-compatible `USER:/ASSISTANT:` prompt bounded to 160 chars.

    Keeps the latest user exchange intact and adds as many most-recent prior
    `(user, assistant)` turns as fit inside `sequence_length`; if the latest exchange
    alone exceeds `sequence_length`, takes its trailing `sequence_length` characters.
    """
    clean_latest = normalize_input_text(latest_user_message).strip()
    latest_block = f"{USER_PREFIX} {clean_latest}\n{ASSISTANT_PREFIX} "

    included_history_blocks: list[str] = []
    running_len = len(latest_block)
    dropped = 0

    for idx, (past_u, past_a) in enumerate(reversed(history_turns)):
        u_clean = normalize_input_text(past_u).strip()
        a_clean = normalize_input_text(past_a).strip()
        if not u_clean and not a_clean:
            continue
        turn_block = f"{USER_PREFIX} {u_clean}\n{ASSISTANT_PREFIX} {a_clean}\n"
        if running_len + len(turn_block) <= sequence_length:
            included_history_blocks.insert(0, turn_block)
            running_len += len(turn_block)
        else:
            dropped = len(history_turns) - idx
            break

    full_context = "".join(included_history_blocks) + latest_block
    clipped = full_context[-sequence_length:]
    return clipped, len(included_history_blocks), dropped


def generate_chat_reply(
    model: tf.keras.Model,
    model_name: str,
    user_message: str,
    history_turns: list[tuple[str, str]],
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    *,
    max_chars: int = DEFAULT_CHAT_LENGTH,
    temperature: float = DEFAULT_CHAT_TEMPERATURE,
    top_k: int = DEFAULT_CHAT_TOP_K,
    repetition_penalty: float = DEFAULT_CHAT_REPETITION_PENALTY,
    stop_on_sentence_end: bool = True,
    random_seed: int | None = None,
    use_seed: bool = False,
    sequence_length: int = ENHANCED_SEQUENCE_LENGTH,
) -> ChatTurnResult:
    """Generate a single assistant response turn from enhanced LSTM/GRU with turn stopping."""
    canonical_name = validate_enhanced_model_name(model_name)
    valid_len, valid_temp, valid_top_k, valid_rep, valid_seed = validate_enhanced_generation_params(
        num_chars=max_chars,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        random_seed=random_seed,
        use_seed=use_seed,
        min_len=MIN_CHAT_LENGTH,
        max_len=MAX_CHAT_LENGTH,
        vocab_size=len(char_to_id),
    )

    msg_check = require_valid_enhanced_prompt(user_message, char_to_id, sequence_length=sequence_length)
    for past_u, past_a in history_turns:
        if past_u.strip():
            encode_enhanced_text(past_u, char_to_id)
        if past_a.strip():
            encode_enhanced_text(past_a, char_to_id)

    formatted_ctx, turns_included, turns_dropped = format_conversation_context(
        history_turns=history_turns,
        latest_user_message=msg_check.normalized_prompt,
        sequence_length=sequence_length,
    )
    input_ids = prepare_enhanced_input_ids(formatted_ctx, char_to_id, sequence_length=sequence_length)
    norm_i2c = {int(k): str(v) for k, v in id_to_char.items()}

    use_compiled = True
    try:
        step_fn = get_enhanced_compiled_step(model, sequence_length=sequence_length)
    except Exception:
        use_compiled = False

    if valid_seed is not None:
        tf.random.set_seed(valid_seed)

    generated_chars: list[str] = []
    recent_ids: list[int] = list(encode_enhanced_text(formatted_ctx, char_to_id)[-DEFAULT_REPETITION_WINDOW:])
    stop_reason = "max_length"
    min_chat_sentence_chars = min(45, max(20, valid_len // 3))

    t0 = time.perf_counter()
    engine_used = "enhanced_compiled_tf_function" if use_compiled else "enhanced_baseline_fallback"
    for _ in range(valid_len):
        window_list = input_ids[-sequence_length:]
        if use_compiled:
            try:
                logits = step_fn(tf.constant([window_list], dtype=tf.int32))[0].numpy()
            except Exception:
                use_compiled = False
                engine_used = "enhanced_baseline_fallback"
                logits = model(np.array([window_list], dtype=np.int32), training=False)[0, -1, :].numpy()
        else:
            logits = model(np.array([window_list], dtype=np.int32), training=False)[0, -1, :].numpy()

        next_id = sample_next_token_id(
            logits,
            temperature=valid_temp,
            top_k=valid_top_k,
            repetition_penalty=valid_rep,
            recent_ids=recent_ids,
        )
        generated_chars.append(norm_i2c[next_id])
        input_ids.append(next_id)
        recent_ids.append(next_id)

        cur_text = "".join(generated_chars)
        trimmed_text, found_marker = _trim_stop_marker(cur_text)
        if found_marker is not None:
            generated_chars = list(trimmed_text)
            stop_reason = "turn_boundary"
            break
        if stop_on_sentence_end and _should_stop_sentence(cur_text, min_chat_sentence_chars):
            generated_chars.pop()
            stop_reason = "sentence_end"
            break

    elapsed = time.perf_counter() - t0
    raw_reply = "".join(generated_chars).strip()
    if not raw_reply:
        raw_reply = "(Model reached a turn marker immediately without generating content; try adjusting temperature or rephrasing.)"

    cps = (len(raw_reply) / elapsed) if elapsed > 0 else 0.0
    return ChatTurnResult(
        model_name=canonical_name,
        checkpoint_name=ENHANCED_MODEL_PATHS[canonical_name].name,
        user_message=msg_check.normalized_prompt.strip(),
        reply=raw_reply,
        formatted_context=formatted_ctx,
        context_chars_used=min(len(formatted_ctx), sequence_length),
        turns_included=turns_included,
        turns_dropped=turns_dropped,
        num_chars_generated=len(raw_reply),
        temperature=valid_temp,
        top_k=valid_top_k,
        repetition_penalty=valid_rep,
        stop_reason=stop_reason,
        random_seed=valid_seed,
        elapsed_seconds=elapsed,
        chars_per_second=cps,
        engine_used=engine_used,
    )
