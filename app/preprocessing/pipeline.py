
import json
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from scipy.sparse import save_npz

from app.dataset.dataset_loader import load_dataset
from app.preprocessing.text_cleaner import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "preprocessing"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def run_preprocessing():

    try:

        print("=" * 55)
        print("SPAMMAILQORA AI - PHASE 2")
        print("DATASET AND TEXT PREPROCESSING")
        print("=" * 55)

        # 1. Load dataset
        data = load_dataset()

        print("\nStep 1: Dataset loaded successfully.")

        # 2. Clean email messages
        print("\nStep 2: Cleaning email messages...")

        data["text"] = data["text"].apply(clean_text)

        # Remove messages that became empty
        data = data[
            data["text"].str.strip() != ""
        ].copy()

        # 3. Prepare input and target
        X = data["text"]
        y = data["label"]

        if y.value_counts().min() < 2:
            raise ValueError(
                "Not enough examples for stratified splitting."
            )

        # 4. Split dataset
        print("\nStep 3: Splitting dataset...")

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=0.20,

            random_state=42,

            stratify=y

        )

        print("Training samples:", len(X_train))
        print("Testing samples:", len(X_test))

        # 5. Create TF-IDF vectorizer
        print("\nStep 4: Creating TF-IDF features...")

        vectorizer = TfidfVectorizer(

            max_features=10000,

            ngram_range=(1, 2),

            min_df=1,

            max_df=0.98,

            sublinear_tf=True,

            strip_accents="unicode"

        )

        # Fit only on training data
        X_train_tfidf = vectorizer.fit_transform(
            X_train
        )

        # Transform testing data
        X_test_tfidf = vectorizer.transform(
            X_test
        )

        print(
            "Training feature shape:",
            X_train_tfidf.shape
        )

        print(
            "Testing feature shape:",
            X_test_tfidf.shape
        )

        # 6. Create output directories
        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        PROCESSED_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # 7. Save vectorizer
        vectorizer_path = (
            MODEL_DIR / "tfidf_vectorizer.joblib"
        )

        joblib.dump(
            vectorizer,
            vectorizer_path
        )

        # 8. Save sparse TF-IDF matrices
        save_npz(
            PROCESSED_DIR / "X_train_tfidf.npz",
            X_train_tfidf
        )

        save_npz(
            PROCESSED_DIR / "X_test_tfidf.npz",
            X_test_tfidf
        )

        # 9. Save split datasets
        train_data = X_train.to_frame(
            name="text"
        )

        train_data["label"] = y_train

        test_data = X_test.to_frame(
            name="text"
        )

        test_data["label"] = y_test

        train_data.to_csv(
            PROCESSED_DIR / "train.csv",
            index=False
        )

        test_data.to_csv(
            PROCESSED_DIR / "test.csv",
            index=False
        )

        # 10. Save labels in matching matrix order
        y_train.to_csv(
            PROCESSED_DIR / "y_train.csv",
            index=False,
            header=True
        )

        y_test.to_csv(
            PROCESSED_DIR / "y_test.csv",
            index=False,
            header=True
        )

        # 11. Save metadata
        metadata = {

            "project": "SpamMailQora AI",

            "phase": 2,

            "total_samples": len(data),

            "training_samples": len(X_train),

            "testing_samples": len(X_test),

            "test_size": 0.20,

            "random_state": 42,

            "feature_extraction": "TF-IDF",

            "max_features": 10000,

            "ngram_range": [1, 2],

            "number_of_features": int(
                X_train_tfidf.shape[1]
            )

        }

        with open(
            MODEL_DIR / "metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        print("\nStep 5: Saving completed.")

        print("\nPreprocessing Summary:")

        print("Total emails:", len(data))

        print("Training emails:", len(X_train))

        print("Testing emails:", len(X_test))

        print(
            "TF-IDF vocabulary:",
            X_train_tfidf.shape[1]
        )

        print(
            "\nVectorizer saved:",
            vectorizer_path
        )

        print("\nPHASE 2 PREPROCESSING COMPLETED!")

        return {

            "X_train": X_train_tfidf,

            "X_test": X_test_tfidf,

            "y_train": y_train,

            "y_test": y_test,

            "vectorizer": vectorizer

        }

    except Exception as error:

        raise RuntimeError(
            f"Preprocessing pipeline failed: {error}"
        ) from error


if __name__ == "__main__":

    run_preprocessing()
