
import pandas as pd
import zipfile
import io

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "enron_spam_data.zip"

OUTPUT_PATH = PROJECT_ROOT / "data" / "emails.csv"


def prepare_dataset():

    try:

        if not ZIP_PATH.exists():
            raise FileNotFoundError(
                f"Dataset ZIP not found: {ZIP_PATH}"
            )

        print("Opening dataset archive...")

        with zipfile.ZipFile(ZIP_PATH, "r") as archive:

            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(
                    (".csv", ".csv.gz")
                )
            ]

            if not csv_files:
                raise ValueError(
                    "No CSV file found inside dataset ZIP."
                )

            selected_file = csv_files[0]

            print(f"Reading: {selected_file}")

            file_bytes = archive.read(selected_file)

            compression = (
                "gzip"
                if selected_file.lower().endswith(".gz")
                else None
            )

            data = pd.read_csv(
                io.BytesIO(file_bytes),
                compression=compression,
                low_memory=False
            )

        # Normalize column names
        data.columns = [
            str(column).strip().lower()
            for column in data.columns
        ]

        required_columns = {
            "subject",
            "message",
            "spam/ham"
        }

        if not required_columns.issubset(data.columns):
            raise ValueError(
                f"Unexpected dataset columns: {list(data.columns)}"
            )

        # Combine subject and message
        subject = data["subject"].fillna("").astype(str)

        message = data["message"].fillna("").astype(str)

        data["text"] = (
            subject.str.strip() + " " +
            message.str.strip()
        ).str.strip()

        # Normalize labels
        data["label"] = (
            data["spam/ham"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        data = data[
            data["label"].isin(["spam", "ham"])
        ]

        # Keep only the existing Phase 1 interface
        data = data[["text", "label"]]

        # Remove empty email messages
        data = data[
            data["text"].str.strip() != ""
        ]

        if data.empty:
            raise ValueError(
                "No valid email messages found."
            )

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data.to_csv(
            OUTPUT_PATH,
            index=False,
            encoding="utf-8"
        )

        print("\nDataset preparation completed!")

        print(f"Total emails: {len(data)}")

        print("\nLabel distribution:")
        print(data["label"].value_counts())

        print(f"\nSaved dataset: {OUTPUT_PATH}")

        return data

    except Exception as error:

        raise RuntimeError(
            f"Dataset preparation failed: {error}"
        ) from error


if __name__ == "__main__":

    prepare_dataset()
