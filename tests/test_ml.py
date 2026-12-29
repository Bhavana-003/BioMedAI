
import math
import pytest

from app.ml import train, predict


EXPECTED_MODELS = {
    "Logistic regression",
    "Random forest",
    "PyTorch MLP",
    "TensorFlow MLP",
}


def test_models():
    d, *_, metrics = train()

    # Verify all four models are available
    assert set(metrics) == EXPECTED_MODELS

    # Verify evaluation metrics
    for name, scores in metrics.items():

        for metric in ["accuracy", "precision", "recall", "f1"]:

            assert metric in scores
            assert math.isfinite(scores[metric])
            assert 0 <= scores[metric] <= 1

    # Verify predictions using a sample dataset row
    values = d.data.iloc[0].tolist()

    predictions = predict(values)

    assert set(predictions) == EXPECTED_MODELS

    for score in predictions.values():

        assert math.isfinite(score)
        assert 0 <= score <= 1


def test_invalid():

    with pytest.raises(ValueError):
        predict([1, 2, 3])
