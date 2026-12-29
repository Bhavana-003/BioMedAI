
import json
import joblib
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def train_tensorflow_model():

    # Set random seed for reproducibility
    tf.keras.utils.set_random_seed(42)

    # Load Wisconsin Breast Cancer Dataset
    dataset = load_breast_cancer()

    X = dataset.data

    # Malignant = 1, Benign = 0
    y = 1 - dataset.target

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Build TensorFlow neural network
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(30,)),

        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(16, activation="relu"),

        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    print("\nTraining TensorFlow Neural Network...\n")

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=16,
        verbose=1
    )

    # Generate predictions
    probabilities = model.predict(
        X_test,
        verbose=0
    ).flatten()

    predictions = (probabilities >= 0.5).astype(int)

    # Evaluate model
    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        )
    }

    # Display evaluation results
    print("\n================================")
    print("TensorFlow Model Results")
    print("================================")

    for name, value in metrics.items():
        print(f"{name.capitalize()}: {value * 100:.2f}%")

    return model, scaler, metrics


def save_model_artifacts(model, scaler, metrics):

    # Create model_artifacts folder
    folder = (
        Path(__file__).resolve().parent.parent
        / "model_artifacts"
    )

    folder.mkdir(parents=True, exist_ok=True)

    # Save trained TensorFlow model
    model_path = folder / "tensorflow_model.keras"

    model.save(model_path)

    # Save fitted feature scaler
    scaler_path = folder / "tensorflow_scaler.joblib"

    joblib.dump(scaler, scaler_path)

    # Save evaluation metrics
    metrics_path = folder / "tensorflow_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    # Display saved file locations
    print("\n================================")
    print("TensorFlow Model Saved Successfully!")
    print("================================")

    print("Model:", model_path)
    print("Scaler:", scaler_path)
    print("Metrics:", metrics_path)

    print("\nAll model artifacts saved successfully!")


if __name__ == "__main__":

    # Train and evaluate the model
    model, scaler, metrics = train_tensorflow_model()

    # Save trained model and evaluation results
    save_model_artifacts(model, scaler, metrics)
