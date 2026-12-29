
import json
import sys
import joblib
import numpy as np
import tensorflow as tf

from pathlib import Path


ARTIFACTS = (
    Path(__file__).resolve().parent.parent
    / "model_artifacts"
)


def predict_tensorflow(values):

    # Validate input features
    x = np.asarray(values, dtype=float)

    if x.shape != (30,) or not np.isfinite(x).all():
        raise ValueError(
            "Provide 30 finite numeric features"
        )

    # Load saved model
    model = tf.keras.models.load_model(
        ARTIFACTS / "tensorflow_model.keras",
        compile=False
    )

    # Load saved scaler
    scaler = joblib.load(
        ARTIFACTS / "tensorflow_scaler.joblib"
    )

    # Preprocess input
    x = x.reshape(1, -1)
    x = scaler.transform(x)

    # Generate malignant class score
    probability = float(
        model.predict(x, verbose=0)[0][0]
    )

    return probability


if __name__ == "__main__":

    if "--test" in sys.argv:

        from sklearn.datasets import load_breast_cancer

        dataset = load_breast_cancer()

        values = dataset.data[0].tolist()

    else:

        values = json.load(sys.stdin)

    probability = predict_tensorflow(values)

    print(json.dumps({
        "TensorFlow MLP": probability
    }))
