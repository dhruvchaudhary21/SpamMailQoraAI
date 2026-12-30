
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
PREPROCESSING_DIR = MODEL_DIR / "preprocessing"

X_TRAIN_PATH = PROCESSED_DIR / "X_train_tfidf.npz"
X_TEST_PATH = PROCESSED_DIR / "X_test_tfidf.npz"

Y_TRAIN_PATH = PROCESSED_DIR / "y_train.csv"
Y_TEST_PATH = PROCESSED_DIR / "y_test.csv"

VECTORIZER_PATH = (
    PREPROCESSING_DIR / "tfidf_vectorizer.joblib"
)

NAIVE_BAYES_PATH = MODEL_DIR / "naive_bayes.joblib"

LOGISTIC_PATH = MODEL_DIR / "logistic_regression.joblib"

BEST_MODEL_PATH = MODEL_DIR / "spam_model.joblib"

RESULTS_PATH = MODEL_DIR / "evaluation_results.json"


# --------------------------------------------------
# LOAD LABELS
# --------------------------------------------------

def load_labels(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Label file not found: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    if dataframe.empty:
        raise ValueError(
            f"Label file is empty: {file_path}"
        )

    if "label" in dataframe.columns:
        labels = dataframe["label"]

    else:
        # Supports CSV files saved without a named label column.
        labels = dataframe.iloc[:, 0]

    labels = labels.astype(str).str.strip().str.lower()

    if labels.isna().any():
        raise ValueError("Labels contain missing values.")

    return labels.to_numpy()


# --------------------------------------------------
# LOAD PHASE 2 DATA
# --------------------------------------------------

def load_prepared_data():

    required_files = [
        X_TRAIN_PATH,
        X_TEST_PATH,
        Y_TRAIN_PATH,
        Y_TEST_PATH,
        VECTORIZER_PATH
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required Phase 2 artifact missing: {file_path}\n"
                "Run your existing Phase 2 preprocessing pipeline first."
            )

    X_train = load_npz(X_TRAIN_PATH)
    X_test = load_npz(X_TEST_PATH)

    y_train = load_labels(Y_TRAIN_PATH)
    y_test = load_labels(Y_TEST_PATH)

    vectorizer = joblib.load(VECTORIZER_PATH)

    if X_train.shape[0] != len(y_train):
        raise ValueError(
            "Training features and labels have different lengths."
        )

    if X_test.shape[0] != len(y_test):
        raise ValueError(
            "Testing features and labels have different lengths."
        )

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Training and testing feature dimensions do not match."
        )

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "Training data must contain at least two classes."
        )

    return X_train, X_test, y_train, y_test, vectorizer


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    classes = list(model.classes_)

    # Treat spam as the positive class when available.
    positive_label = (
        "spam" if "spam" in classes else classes[-1]
    )

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label=positive_label,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                pos_label=positive_label,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                pos_label=positive_label,
                zero_division=0
            )
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        zero_division=0
    )

    return metrics, matrix, report


# --------------------------------------------------
# TRAIN BOTH MODELS
# --------------------------------------------------

def train_model():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading Phase 2 prepared dataset...")

    X_train, X_test, y_train, y_test, vectorizer = (
        load_prepared_data()
    )

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])
    print("TF-IDF features:", X_train.shape[1])

    # ----------------------------------------------
    # MODEL 1: MULTINOMIAL NAIVE BAYES
    # ----------------------------------------------

    print("\nTraining Multinomial Naive Bayes...")

    naive_bayes = MultinomialNB(alpha=1.0)

    naive_bayes.fit(X_train, y_train)

    nb_metrics, nb_matrix, nb_report = evaluate_model(
        naive_bayes,
        X_test,
        y_test
    )

    joblib.dump(
        naive_bayes,
        NAIVE_BAYES_PATH
    )

    # ----------------------------------------------
    # MODEL 2: LOGISTIC REGRESSION
    # ----------------------------------------------

    print("\nTraining Logistic Regression...")

    logistic = LogisticRegression(
        max_iter=2000,
        random_state=42,
        solver="liblinear"
    )

    logistic.fit(X_train, y_train)

    lr_metrics, lr_matrix, lr_report = evaluate_model(
        logistic,
        X_test,
        y_test
    )

    joblib.dump(
        logistic,
        LOGISTIC_PATH
    )

    # ----------------------------------------------
    # COMPARE MODELS
    # ----------------------------------------------

    results = {
        "Multinomial Naive Bayes": {
            "metrics": nb_metrics,
            "confusion_matrix": nb_matrix.tolist(),
            "classification_report": nb_report
        },

        "Logistic Regression": {
            "metrics": lr_metrics,
            "confusion_matrix": lr_matrix.tolist(),
            "classification_report": lr_report
        }
    }

    print("\n========== MODEL COMPARISON ==========")

    print(
        f"{'Metric':<15}"
        f"{'Naive Bayes':<18}"
        f"{'Logistic Regression':<20}"
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]:

        print(
            f"{metric:<15}"
            f"{nb_metrics[metric]:<18.4f}"
            f"{lr_metrics[metric]:<20.4f}"
        )

    # ----------------------------------------------
    # SELECT BEST MODEL
    # ----------------------------------------------

    # Primary selection: F1-score.
    # Tie-breaker: accuracy.

    model_candidates = [
        (
            "Multinomial Naive Bayes",
            naive_bayes,
            nb_metrics
        ),
        (
            "Logistic Regression",
            logistic,
            lr_metrics
        )
    ]

    best_name, best_model, best_metrics = max(
        model_candidates,
        key=lambda item: (
            item[2]["f1_score"],
            item[2]["accuracy"]
        )
    )

    # Save selected model and its vectorizer together.
    # This preserves a convenient standalone artifact.

    best_artifact = {
        "model": best_model,
        "vectorizer": vectorizer,
        "model_name": best_name,
        "classes": list(best_model.classes_)
    }

    joblib.dump(
        best_artifact,
        BEST_MODEL_PATH
    )

    # Save evaluation results.

    results["best_model"] = best_name

    results["selection_metric"] = (
        "F1-score, with accuracy as tie-breaker"
    )

    results["selected_model_metrics"] = best_metrics

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ----------------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------------

    print("\n========== NAIVE BAYES ==========")

    print(nb_report)

    print("Confusion Matrix:")
    print(nb_matrix)

    print("\n========== LOGISTIC REGRESSION ==========")

    print(lr_report)

    print("Confusion Matrix:")
    print(lr_matrix)

    print("\n========== BEST MODEL ==========")

    print("Selected model:", best_name)

    print(
        "Accuracy:",
        round(best_metrics["accuracy"], 4)
    )

    print(
        "Precision:",
        round(best_metrics["precision"], 4)
    )

    print(
        "Recall:",
        round(best_metrics["recall"], 4)
    )

    print(
        "F1-score:",
        round(best_metrics["f1_score"], 4)
    )

    print("\nSaved model:", BEST_MODEL_PATH)
    print("Saved vectorizer:", VECTORIZER_PATH)
    print("Saved results:", RESULTS_PATH)

    return best_model


# --------------------------------------------------
# LOAD SAVED MODEL
# --------------------------------------------------

def load_model():

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model() first."
        )

    artifact = joblib.load(BEST_MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError("Invalid saved model artifact.")

    return artifact["model"]


def load_vectorizer():

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifact not found."
        )

    artifact = joblib.load(BEST_MODEL_PATH)

    return artifact["vectorizer"]


# --------------------------------------------------
# RUN PHASE 3
# --------------------------------------------------

if __name__ == "__main__":

    train_model()
