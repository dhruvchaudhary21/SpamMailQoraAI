
import joblib

from pathlib import Path

from app.preprocessing.text_cleaner import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.joblib"


class SpamPredictor:

    def __init__(self):

        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    "Trained model not found. "
                    "Run python -m app.main first."
                )

            self.model = joblib.load(MODEL_PATH)

        except Exception as error:
            raise RuntimeError(
                f"Could not load prediction model: {error}"
            ) from error

    def predict(self, email_text):

        try:
            if not isinstance(email_text, str):
                raise TypeError("Email must be a string.")

            if not email_text.strip():
                raise ValueError("Email cannot be empty.")

            cleaned_email = clean_text(email_text)

            if not cleaned_email:
                raise ValueError(
                    "Email contains no usable text."
                )

            prediction = self.model.predict(
                [cleaned_email]
            )[0]

            probabilities = self.model.predict_proba(
                [cleaned_email]
            )[0]

            class_labels = self.model.classes_

            confidence = float(
                probabilities[
                    list(class_labels).index(prediction)
                ]
            )

            return {
                "prediction": str(prediction),
                "is_spam": prediction == "spam",
                "confidence": round(confidence * 100, 2)
            }

        except Exception as error:
            raise ValueError(
                f"Prediction failed: {error}"
            ) from error
