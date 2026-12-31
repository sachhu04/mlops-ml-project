from pathlib import Path
import json
import joblib

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts"


def train():
    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )

    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    accuracy = accuracy_score(y_test, predicted)

    OUT.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, OUT / "iris_model.joblib")

    metrics = {
        "accuracy": float(accuracy),
        "test_samples": int(len(y_test)),
        "classes": iris.target_names.tolist()
    }

    (OUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print(f"Test accuracy: {accuracy:.3f}")

    print(classification_report(
        y_test,
        predicted,
        target_names=iris.target_names
    ))

    print(f"Saved model: {OUT / 'iris_model.joblib'}")
    print(f"Saved metrics: {OUT / 'metrics.json'}")

    return accuracy


if __name__ == "__main__":
    train()