
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from app.dataset.dataset_loader import load_dataset
from app.preprocessing.text_cleaner import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.joblib"


def train_model():

    try:
        print("Loading email dataset...")

        data = load_dataset()

        X = data["text"].apply(clean_text)
        y = data["label"]

        if y.value_counts().min() < 2:
            raise ValueError(
                "At least two examples per class are required."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

        model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2)
                )
            ),
            (
                "classifier",
                MultinomialNB()
            )
        ])

        print("Training spam detection model...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print("\nModel evaluation:")
        print(f"Accuracy: {accuracy:.2%}")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        # Retrain using the complete dataset
        model.fit(X, y)

        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(model, MODEL_PATH)

        print(f"Model saved successfully: {MODEL_PATH}")

        return model

    except Exception as error:
        raise RuntimeError(
            f"Model training failed: {error}"
        ) from error
