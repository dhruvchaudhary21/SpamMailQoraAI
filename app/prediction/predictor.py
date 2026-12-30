
import joblib

from pathlib import Path

from app.preprocessing.text_cleaner import clean_text


ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models" / "spam_model.joblib"


class SpamPredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model not found. Train the Phase 3 models first."
            )

        artifact = joblib.load(MODEL_PATH)

        self.model = artifact["model"]
        self.vectorizer = artifact["vectorizer"]
        self.model_name = artifact["model_name"]

    def predict(self, email_text):

        if not isinstance(email_text, str):
            raise TypeError(
                "Email text must be a string."
            )

        if not email_text.strip():
            raise ValueError(
                "Email text cannot be empty."
            )

        cleaned_text = clean_text(email_text)

        features = self.vectorizer.transform(
            [cleaned_text]
        )

        prediction = self.model.predict(
            features
        )[0]

        probabilities = self.model.predict_proba(
            features
        )[0]

        classes = list(self.model.classes_)

        predicted_index = classes.index(prediction)

        confidence = float(
            probabilities[predicted_index]
        )

        is_spam = str(prediction).lower() == "spam"

        return {
            "prediction": str(prediction),
            "is_spam": is_spam,
            "confidence": round(confidence, 4),
            "model": self.model_name
        }
