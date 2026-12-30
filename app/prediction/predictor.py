
from pathlib import Path

import joblib

from app.preprocessing.text_cleaner import clean_text


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "spam_model.joblib"


# These are indicators to display, not explanations of model behavior.
SUSPICIOUS_KEYWORDS = [
    "free",
    "winner",
    "congratulations",
    "claim now",
    "click here",
    "limited time",
    "urgent",
    "verify your account",
    "verify account",
    "password",
    "bank account",
    "wire transfer",
    "cash prize",
    "gift card",
    "you have won",
    "act now",
]


class SpamPredictor:
    """Reusable email spam prediction service."""

    def __init__(self, model_path=MODEL_PATH, model=None, vectorizer=None):
        self.model_name = "Custom model"

        # Dependency injection makes the service easy to test.
        if model is not None and vectorizer is not None:
            self.model = model
            self.vectorizer = vectorizer
            return

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}. "
                "Run Phase 3 training first."
            )

        artifact = joblib.load(model_path)

        if not isinstance(artifact, dict):
            raise ValueError(
                "Invalid model artifact. Expected a dictionary containing "
                "'model' and 'vectorizer'."
            )

        self.model = artifact.get("model")
        self.vectorizer = artifact.get("vectorizer")
        self.model_name = artifact.get("model_name", "Trained model")

        if self.model is None or self.vectorizer is None:
            raise ValueError(
                "Model artifact must contain both model and vectorizer."
            )

    @staticmethod
    def _combine_email(email_text=None, subject=None, body=None):
        """Validate and combine the subject and body."""

        if email_text is not None:
            if not isinstance(email_text, str):
                raise ValueError("Email text must be a string.")

            if subject is not None or body is not None:
                raise ValueError(
                    "Use either email_text or subject/body, not both."
                )

            combined = email_text

        else:
            subject = "" if subject is None else subject
            body = "" if body is None else body

            if not isinstance(subject, str) or not isinstance(body, str):
                raise ValueError("Subject and body must be strings.")

            combined = f"{subject.strip()} {body.strip()}"

        combined = combined.strip()

        if not combined:
            raise ValueError("Email subject or body cannot be empty.")

        if len(combined) > 50000:
            raise ValueError("Email content cannot exceed 50,000 characters.")

        return combined

    @staticmethod
    def _find_suspicious_keywords(email_text):
        """Return matching indicators without assigning explanations."""

        text = email_text.lower()

        return [
            keyword
            for keyword in SUSPICIOUS_KEYWORDS
            if keyword in text
        ]

    @staticmethod
    def _get_spam_class_index(classes):
        """Find the class representing spam."""

        for index, label in enumerate(classes):
            normalized = str(label).strip().lower()

            if normalized in {"spam", "junk", "1", "true"}:
                return index

        raise ValueError(
            f"Could not identify the spam class in model classes: {classes}"
        )

    def predict(self, email_text=None, *, subject=None, body=None):
        """
        Predict an email.

        Existing usage:
            predict("Some email text")

        New usage:
            predict(subject="Offer", body="Claim your prize")
        """

        combined_text = self._combine_email(
            email_text=email_text,
            subject=subject,
            body=body,
        )

        cleaned_text = clean_text(combined_text)

        if not cleaned_text:
            raise ValueError("Email contains no usable text after preprocessing.")

        features = self.vectorizer.transform([cleaned_text])

        prediction_label = self.model.predict(features)[0]

        if not hasattr(self.model, "predict_proba"):
            raise RuntimeError(
                "The trained model does not support probability prediction."
            )

        probabilities = self.model.predict_proba(features)[0]
        classes = list(self.model.classes_)

        spam_index = self._get_spam_class_index(classes)
        spam_probability = float(probabilities[spam_index])

        confidence = float(max(probabilities))
        is_spam = (
            str(prediction_label).strip().lower()
            in {"spam", "junk", "1", "true"}
        )

        return {
            "prediction": "Spam" if is_spam else "Not Spam",
            "is_spam": is_spam,
            "spam_probability": round(spam_probability * 100, 2),
            "confidence": round(confidence * 100, 2),
            "suspicious_keywords": self._find_suspicious_keywords(
                combined_text
            ),
            "indicator_note": (
                "Keyword matches are supporting indicators only. "
                "They are not explanations of the model's prediction."
            ),
            "model": self.model_name,
        }
