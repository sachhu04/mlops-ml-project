from pathlib import Path
import joblib

MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "iris_model.joblib"


def predict(features):
    model = joblib.load(MODEL)
    return int(model.predict([features])[0])


if __name__ == "__main__":
    print(
        "Predicted class index:",
        predict([5.1, 3.5, 1.4, 0.2])
    )