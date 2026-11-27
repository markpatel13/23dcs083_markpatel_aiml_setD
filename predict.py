"""Predict whether one SMS message is spam or ham."""

from __future__ import annotations

import argparse
from pathlib import Path

from joblib import load
from sklearn.pipeline import Pipeline

from train import ID_TO_LABEL, LABEL_TO_ID


MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"


def predict_sms(model: Pipeline, text: str) -> dict[str, float | str]:
    """Return a label and class probabilities for a non-empty SMS string."""
    if not isinstance(text, str):
        raise TypeError("SMS input must be a string.")
    if not text.strip():
        raise ValueError("SMS input must not be empty or whitespace-only.")

    predicted_id = int(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    classes = list(model.classes_)
    return {
        "label": ID_TO_LABEL[predicted_id],
        "ham_probability": float(probabilities[classes.index(LABEL_TO_ID["ham"])]),
        "spam_probability": float(probabilities[classes.index(LABEL_TO_ID["spam"])]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sms",
        nargs="?",
        default="",
        help="One SMS message, quoted if it contains spaces.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Path to the serialized TF-IDF and classifier pipeline.",
    )
    args = parser.parse_args()

    try:
        model = load(args.model)
        result = predict_sms(model, args.sms)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    print(f"Prediction: {result['label']}")
    print(f"Ham probability: {result['ham_probability']:.4f}")
    print(f"Spam probability: {result['spam_probability']:.4f}")


if __name__ == "__main__":
    main()
