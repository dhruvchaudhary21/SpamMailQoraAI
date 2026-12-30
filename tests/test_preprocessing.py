
import pandas as pd
import pytest

from sklearn.feature_extraction.text import TfidfVectorizer

from app.preprocessing.text_cleaner import (
    clean_text,
    clean_emails
)

from app.dataset.dataset_loader import load_dataset


def test_lowercase_conversion():

    assert clean_text("HELLO WORLD") == "hello world"


def test_html_removal():

    result = clean_text("<b>Congratulations</b>")

    assert result == "congratulations"


def test_url_removal():

    result = clean_text(
        "Visit https://example.com today"
    )

    assert result == "visit today"


def test_email_address_removal():

    result = clean_text(
        "Contact user@example.com today"
    )

    assert result == "contact today"


def test_punctuation_removal():

    result = clean_text("Hello!!! Welcome???")

    assert result == "hello welcome"


def test_whitespace_removal():

    result = clean_text("  Hello     World  ")

    assert result == "hello world"


def test_empty_message():

    assert clean_text("") == ""


def test_invalid_message():

    with pytest.raises(ValueError):

        clean_text(None)


def test_batch_cleaning():

    emails = [
        "HELLO WORLD!!!",
        "FREE MONEY NOW!!!"
    ]

    result = clean_emails(emails)

    assert result == [
        "hello world",
        "free money now"
    ]


def test_invalid_batch():

    with pytest.raises(ValueError):

        clean_emails("not a list")


def test_dataset_duplicate_removal(tmp_path):

    dataset = pd.DataFrame({
        "text": [
            "Hello",
            "Hello",
            "How are you?",
            "Free money",
            "Win a prize",
            "Free money"
        ],
        "label": [
            "ham",
            "ham",
            "ham",
            "spam",
            "spam",
            "spam"
        ]
    })

    file_path = tmp_path / "emails.csv"
    dataset.to_csv(file_path, index=False)

    result = load_dataset(file_path)

    assert len(result) == 4
    assert result["label"].nunique() == 2
    assert result["label"].value_counts()["ham"] == 2
    assert result["label"].value_counts()["spam"] == 2

    assert not result.duplicated(
        subset=["text", "label"]
    ).any()

def test_tfidf_feature_extraction():

    training_emails = [
        "free money offer",
        "win free prize",
        "project meeting",
        "team meeting today"
    ]

    test_emails = [
        "free prize today"
    ]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2)
    )

    train_features = vectorizer.fit_transform(
        training_emails
    )

    test_features = vectorizer.transform(
        test_emails
    )

    assert train_features.shape[0] == 4

    assert test_features.shape[0] == 1

    assert (
        train_features.shape[1]
        == test_features.shape[1]
    )


def test_test_data_does_not_change_vocabulary():

    training_emails = [
        "free money",
        "project meeting"
    ]

    vectorizer = TfidfVectorizer()

    vectorizer.fit(training_emails)

    original_vocabulary = set(
        vectorizer.vocabulary_.keys()
    )

    vectorizer.transform([
        "brandnewword123"
    ])

    assert set(
        vectorizer.vocabulary_.keys()
    ) == original_vocabulary
