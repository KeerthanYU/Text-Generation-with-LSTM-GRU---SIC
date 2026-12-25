
import os
import json
import math
import tensorflow as tf

from src.train_models import create_dataset


# ==========================================
# EVALUATE A MODEL
# ==========================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name="model",
    batch_size=128
):
    """
    Evaluates a trained model using unseen test data.

    Returns:
        Dictionary containing test loss, accuracy,
        perplexity and parameter count.
    """

    # Prepare test data in batches
    test_dataset = create_dataset(
        X_test,
        y_test,
        batch_size=batch_size,
        shuffle=False
    )

    print(f"\nEvaluating {model_name}...")

    # Evaluate the model
    metrics = model.evaluate(
        test_dataset,
        verbose=1,
        return_dict=True
    )

    test_loss = float(metrics["loss"])
    test_accuracy = float(metrics["accuracy"])

    # Calculate perplexity
    perplexity = math.exp(min(test_loss, 700))

    # Count model parameters
    total_params = model.count_params()
    trainable_params = sum(
        int(tf.size(variable).numpy())
        for variable in model.trainable_weights
    )

    results = {
        "model": model_name,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "perplexity": perplexity,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params
    }

    print(f"\n{model_name} Results")
    print("-------------------------")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
    print(f"Total Parameters: {total_params:,}")

    return results


# ==========================================
# COMPARE LSTM AND GRU
# ==========================================

def compare_models(lstm_results, gru_results):
    """
    Compares the evaluation results of LSTM and GRU.
    Lower loss and perplexity are better.
    Higher accuracy is better.
    """

    print("\n========== MODEL COMPARISON ==========")

    metrics = [
        "test_loss",
        "test_accuracy",
        "perplexity",
        "total_parameters"
    ]

    print(
        f"{'Metric':<25}"
        f"{'LSTM':>15}"
        f"{'GRU':>15}"
    )

    print("-" * 55)

    for metric in metrics:

        lstm_value = lstm_results[metric]
        gru_value = gru_results[metric]

        if metric == "total_parameters":
            print(
                f"{metric:<25}"
                f"{lstm_value:>15,}"
                f"{gru_value:>15,}"
            )
        else:
            print(
                f"{metric:<25}"
                f"{lstm_value:>15.4f}"
                f"{gru_value:>15.4f}"
            )

    # Identify the model with lower test loss
    if lstm_results["test_loss"] < gru_results["test_loss"]:
        print("\nLSTM has lower test loss.")
    elif gru_results["test_loss"] < lstm_results["test_loss"]:
        print("\nGRU has lower test loss.")
    else:
        print("\nBoth models have equal test loss.")


# ==========================================
# SAVE EVALUATION RESULTS
# ==========================================

def save_evaluation_results(
    lstm_results,
    gru_results,
    output_dir="results"
):
    """
    Saves both model evaluation results as JSON.
    """

    os.makedirs(output_dir, exist_ok=True)

    results = {
        "LSTM": lstm_results,
        "GRU": gru_results
    }

    output_path = os.path.join(
        output_dir,
        "evaluation_results.json"
    )

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nEvaluation results saved to: {output_path}")
