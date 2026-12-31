from pathlib import Path
import json
import joblib
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "iris_model.joblib"
METRICS = ROOT / "artifacts" / "metrics.json"


def test_model_and_metrics_exist():
    assert MODEL.is_file()
    assert METRICS.is_file()


def test_metrics_are_valid():
    values = json.loads(
        METRICS.read_text(encoding="utf-8")
    )

    assert 0.0 <= values["accuracy"] <= 1.0
    assert values["test_samples"] > 0


def test_model_loads_and_predicts_valid_classes():
    model = joblib.load(MODEL)
    iris = load_iris()

    predictions = model.predict(iris.data[:5])

    assert predictions.shape == (5,)
    assert np.isin(predictions, [0, 1, 2]).all()


def test_model_meets_accuracy_threshold():
    model = joblib.load(MODEL)
    iris = load_iris()

    _, X_test, _, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    score = accuracy_score(
        y_test,
        model.predict(X_test)
    )

    assert score >= 1.01