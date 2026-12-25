
import numpy as np
import tensorflow as tf

SEQUENCE_LENGTH = 100


def generate_text(
    model,
    seed_text,
    char_to_id,
    id_to_char,
    num_chars=500,
    temperature=0.8
):
    """
    Generate text character by character using a trained LSTM or GRU model.

    Args:
        model: Trained LSTM or GRU model.
        seed_text: Initial text prompt.
        char_to_id: Dictionary mapping characters to integer IDs.
        id_to_char: Dictionary mapping integer IDs to characters.
        num_chars: Number of new characters to generate.
        temperature: Controls randomness in generation.

    Returns:
        Generated text as a string.
    """

    if not seed_text:
        raise ValueError("Seed text cannot be empty.")

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    # Convert JSON keys to integers if necessary.
    id_to_char = {int(key): value for key, value in id_to_char.items()}

    # Convert seed text into integer IDs.
    try:
        input_ids = [char_to_id[char] for char in seed_text]
    except KeyError as error:
        raise ValueError(
            f"Character {error.args[0]!r} is not present in the vocabulary."
        )

    # Keep only the most recent 100 characters if the prompt is longer.
    input_ids = input_ids[-SEQUENCE_LENGTH:]

    # Pad shorter prompts on the left using the space character.
    if len(input_ids) < SEQUENCE_LENGTH:
        pad_id = char_to_id[" "]
        padding = [pad_id] * (SEQUENCE_LENGTH - len(input_ids))
        input_ids = padding + input_ids

    generated_text = seed_text

    for _ in range(num_chars):

        # Prepare model input.
        model_input = np.array([input_ids[-SEQUENCE_LENGTH:]], dtype=np.int32)

        # Predict the next character.
        predictions = model(model_input, training=False)

        # Get predictions for the last timestep.
        logits = predictions[0, -1, :]

        # Apply temperature to control randomness.
        logits = logits / temperature

        # Sample the next character.
        predicted_id = tf.random.categorical(
            tf.expand_dims(logits, axis=0),
            num_samples=1
        )[0, 0].numpy()

        # Convert predicted ID back into a character.
        predicted_char = id_to_char[int(predicted_id)]

        # Append the predicted character.
        generated_text += predicted_char
        input_ids.append(int(predicted_id))

    return generated_text
