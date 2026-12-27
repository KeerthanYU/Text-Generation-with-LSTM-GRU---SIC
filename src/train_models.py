
import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

SEQUENCE_LENGTH = 100
BATCH_SIZE = 128
DEFAULT_EPOCHS = 20
LEARNING_RATE = 0.001


# ==========================================
# LOAD PROCESSED DATA
# ==========================================

def load_datasets(data_dir):
    """
    Loads the six processed NumPy arrays using memory mapping.
    This avoids loading the entire dataset into RAM.
    """

    X_train = np.load(
        os.path.join(data_dir, "X_train.npy"),
        mmap_mode="r"
    )

    y_train = np.load(
        os.path.join(data_dir, "y_train.npy"),
        mmap_mode="r"
    )

    X_val = np.load(
        os.path.join(data_dir, "X_val.npy"),
        mmap_mode="r"
    )

    y_val = np.load(
        os.path.join(data_dir, "y_val.npy"),
        mmap_mode="r"
    )

    X_test = np.load(
        os.path.join(data_dir, "X_test.npy"),
        mmap_mode="r"
    )

    y_test = np.load(
        os.path.join(data_dir, "y_test.npy"),
        mmap_mode="r"
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


# ==========================================
# CREATE BATCHED DATASET
# ==========================================

def create_dataset(X, y, batch_size=128, shuffle=False, seed=42):
    """
    Creates a TensorFlow dataset from memory-mapped arrays.

    Only one batch is loaded into memory at a time.
    """

    if len(X) != len(y):
        raise ValueError("Input and target arrays have different lengths.")

    if X.ndim != 2 or y.ndim != 2:
        raise ValueError("Expected two-dimensional sequence arrays.")

    if X.shape[1] != SEQUENCE_LENGTH or y.shape[1] != SEQUENCE_LENGTH:
        raise ValueError("Unexpected sequence length.")

    rng = np.random.default_rng(seed)

    def batch_generator():

        indices = np.arange(len(X))

        if shuffle:
            rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):

            batch_indices = indices[start:start + batch_size]

            X_batch = np.asarray(
                X[batch_indices],
                dtype=np.int32
            )

            y_batch = np.asarray(
                y[batch_indices],
                dtype=np.int32
            )

            yield X_batch, y_batch

    dataset = tf.data.Dataset.from_generator(
        batch_generator,
        output_signature=(
            tf.TensorSpec(
                shape=(None, SEQUENCE_LENGTH),
                dtype=tf.int32
            ),
            tf.TensorSpec(
                shape=(None, SEQUENCE_LENGTH),
                dtype=tf.int32
            )
        )
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


# ==========================================
# COMPILE MODEL
# ==========================================

def compile_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        ),

        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy"
            )
        ]
    )

    return model


# ==========================================
# TRAIN MODEL
# ==========================================

def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    model_name="model",
    epochs=DEFAULT_EPOCHS,
    batch_size=BATCH_SIZE,
    output_dir="models"
):
    """
    Compiles and trains an LSTM or GRU model.

    Returns:
        model: Trained model
        history: Training history
    """

    os.makedirs(output_dir, exist_ok=True)

    # Prepare training and validation batches
    train_dataset = create_dataset(
        X_train,
        y_train,
        batch_size=batch_size,
        shuffle=True
    )

    val_dataset = create_dataset(
        X_val,
        y_val,
        batch_size=batch_size,
        shuffle=False
    )

    # Compile model
    compile_model(model)

    # Save the best model based on validation loss
    checkpoint_path = os.path.join(
        output_dir,
        f"{model_name}_best.keras"
    )

    callbacks = [

        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
    ]

    # Start training
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Save the model with its best restored weights
    final_path = os.path.join(
        output_dir,
        f"{model_name}_final.keras"
    )

    model.save(final_path)

    # Save training history
    history_path = os.path.join(
        output_dir,
        f"{model_name}_history.json"
    )

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(history_path, "w") as file:
        json.dump(history_data, file, indent=4)

    print(f"\n{model_name} training completed!")
    print("Best checkpoint:", checkpoint_path)
    print("Final model:", final_path)
    print("Training history:", history_path)

    return model, history
