
import tensorflow as tf
from tensorflow.keras import layers, Model


# ==========================================
# MODEL CONFIGURATION
# ==========================================

VOCAB_SIZE = 65
SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 128
HIDDEN_UNITS = 128


# ==========================================
# LSTM MODEL
# ==========================================

def build_lstm_model():

    inputs = layers.Input(
        shape=(SEQUENCE_LENGTH,),
        dtype=tf.int32,
        name="input"
    )

    # Convert character IDs into dense vectors
    x = layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM,
        name="embedding"
    )(inputs)

    # Learn sequential patterns
    x = layers.LSTM(
        HIDDEN_UNITS,
        return_sequences=True,
        name="lstm"
    )(x)

    # Predict scores for all vocabulary characters
    outputs = layers.Dense(
        VOCAB_SIZE,
        name="character_prediction"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="LSTM_Model"
    )

    return model


# ==========================================
# GRU MODEL
# ==========================================

def build_gru_model():

    inputs = layers.Input(
        shape=(SEQUENCE_LENGTH,),
        dtype=tf.int32,
        name="input"
    )

    # Convert character IDs into dense vectors
    x = layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM,
        name="embedding"
    )(inputs)

    # Learn sequential patterns
    x = layers.GRU(
        HIDDEN_UNITS,
        return_sequences=True,
        name="gru"
    )(x)

    # Predict scores for all vocabulary characters
    outputs = layers.Dense(
        VOCAB_SIZE,
        name="character_prediction"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="GRU_Model"
    )

    return model
