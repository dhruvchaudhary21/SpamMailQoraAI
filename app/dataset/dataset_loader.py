
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "emails.csv"


def load_dataset(file_path=DATASET_PATH):

    try:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        data = pd.read_csv(file_path)

        required_columns = {"text", "label"}

        if not required_columns.issubset(data.columns):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        data = data.dropna(subset=["text", "label"])

        data["text"] = data["text"].astype(str).str.strip()
        data["label"] = data["label"].astype(str).str.lower().str.strip()

        data = data[data["text"] != ""]

        valid_labels = {"spam", "ham"}

        if not set(data["label"].unique()).issubset(valid_labels):
            raise ValueError(
                "Labels must contain only spam or ham."
            )

        if data["label"].nunique() != 2:
            raise ValueError(
                "Dataset must contain both spam and ham examples."
            )

        if len(data) < 8:
            raise ValueError(
                "Dataset must contain at least 8 valid emails."
            )

        return data.reset_index(drop=True)

    except Exception as error:
        raise RuntimeError(
            f"Dataset loading failed: {error}"
        ) from error



import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "emails.csv"


def load_dataset(file_path=DATASET_PATH):

    try:

        file_path = Path(file_path)

        if not file_path.exists():

            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        print("Loading dataset using Pandas...")

        data = pd.read_csv(file_path)

        required_columns = {"text", "label"}

        if not required_columns.issubset(data.columns):

            raise ValueError(
                "Dataset must contain text and label columns."
            )

        print("\nOriginal dataset shape:", data.shape)

        # Missing-value report
        print("\nMissing values:")

        print(data.isnull().sum())

        missing_count = data[
            ["text", "label"]
        ].isnull().any(axis=1).sum()

        # Remove missing values
        data = data.dropna(
            subset=["text", "label"]
        ).copy()

        # Normalize data
        data["text"] = (
            data["text"]
            .astype(str)
            .str.strip()
        )

        data["label"] = (
            data["label"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        # Remove empty messages
        data = data[
            data["text"] != ""
        ]

        # Remove invalid labels
        data = data[
            data["label"].isin(["spam", "ham"])
        ]

        # Identify duplicate messages
        duplicate_count = data.duplicated(
            subset=["text", "label"]
        ).sum()

        print("\nMissing records removed:", missing_count)

        print("Duplicate records found:", duplicate_count)

        # Remove duplicate email/label pairs
        data = data.drop_duplicates(
            subset=["text", "label"],
            keep="first"
        )

        # Reset index
        data = data.reset_index(drop=True)

        if data.empty:
            raise ValueError(
                "Dataset contains no valid records."
            )

        if data["label"].nunique() != 2:
            raise ValueError(
                "Dataset must contain spam and ham emails."
            )

        if data["label"].value_counts().min() < 2:
            raise ValueError(
                "Each class needs at least two records."
            )

        print("\nClean dataset shape:", data.shape)

        print("\nFinal label distribution:")

        print(data["label"].value_counts())

        return data

    except Exception as error:

        raise RuntimeError(
            f"Dataset loading failed: {error}"
        ) from error
