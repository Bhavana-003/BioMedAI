
from functools import lru_cache
from pathlib import Path

import os
import sys
import json
import subprocess
import logging

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS = ROOT / "model_artifacts"

TF_PYTHON = os.environ.get(
    "TF_PYTHON",
    sys.executable
)


def tensorflow_available():

    return all(
        (ARTIFACTS / filename).is_file()
        for filename in [
            "tensorflow_model.keras",
            "tensorflow_scaler.joblib",
            "tensorflow_metrics.json"
        ]
    )


def tensorflow_metrics():

    path = ARTIFACTS / "tensorflow_metrics.json"

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tensorflow_prediction(values):

    script = ROOT / "app" / "tensorflow_predict.py"

    result = subprocess.run(
        [TF_PYTHON, str(script)],
        input=json.dumps(values),
        capture_output=True,
        text=True,
        timeout=180,
        check=True
    )

    return json.loads(
        result.stdout.strip().splitlines()[-1]
    )


@lru_cache(maxsize=1)
def train():

    torch.manual_seed(42)
    torch.set_num_threads(1)

    # Load dataset
    d = load_breast_cancer(as_frame=True)

    X = d.data
    y = 1 - d.target.to_numpy()

    # Training and testing split
    a, b, c, e = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler().fit(a)

    a = scaler.transform(a)
    b = scaler.transform(b)

    # Traditional machine learning models
    models = {
        "Logistic regression": LogisticRegression(
            max_iter=1000
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    for model in models.values():
        model.fit(a, c)

    # PyTorch neural network
    net = nn.Sequential(
        nn.Linear(30, 32),
        nn.ReLU(),
        nn.Linear(32, 1)
    )

    opt = torch.optim.Adam(
        net.parameters(),
        lr=0.005
    )

    tx = torch.tensor(
        a,
        dtype=torch.float32
    )

    ty = torch.tensor(
        c,
        dtype=torch.float32
    ).reshape(-1, 1)

    # Train PyTorch model
    for _ in range(100):

        opt.zero_grad()

        loss = nn.functional.binary_cross_entropy_with_logits(
            net(tx),
            ty
        )

        loss.backward()
        opt.step()

    net.eval()

    def neural(x):

        with torch.no_grad():

            return torch.sigmoid(
                net(
                    torch.tensor(
                        x,
                        dtype=torch.float32
                    )
                )
            ).numpy().ravel()

    # Evaluate models
    scores = {
        k: m.predict(b)
        for k, m in models.items()
    }

    scores["PyTorch MLP"] = (
        neural(b) >= 0.5
    ).astype(int)

    metrics = {
        k: {
            "accuracy": float(
                accuracy_score(e, p)
            ),
            "precision": float(
                precision_score(
                    e, p, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    e, p, zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    e, p, zero_division=0
                )
            )
        }
        for k, p in scores.items()
    }

    # Add saved TensorFlow evaluation results
    if tensorflow_available():

        metrics["TensorFlow MLP"] = (
            tensorflow_metrics()
        )

    return d, scaler, models, neural, metrics


def predict(values):

    d, s, models, neural, _ = train()

    x = np.asarray(values, dtype=float)

    # Validate input
    if x.shape != (30,) or not np.isfinite(x).all():

        raise ValueError(
            "Provide 30 finite numeric features"
        )

    # Scale input features
    z = s.transform(
        pd.DataFrame(
            [x],
            columns=d.feature_names
        )
    )

    # Traditional ML predictions
    out = {
        k: float(m.predict_proba(z)[0, 1])
        for k, m in models.items()
    }

    # PyTorch prediction
    out["PyTorch MLP"] = float(
        neural(z)[0]
    )

    # TensorFlow prediction using separate environment
    if tensorflow_available():

        try:

            out.update(
                tensorflow_prediction(x.tolist())
            )

        except (
            OSError,
            subprocess.SubprocessError,
            ValueError
        ) as error:

            logger.warning(
                "TensorFlow prediction unavailable: %s",
                error
            )

    return out
