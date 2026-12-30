
import pytest

from app.preprocessing.text_cleaner import clean_text
from app.dataset.dataset_loader import load_dataset


def test_text_cleaning():

    result = clean_text(
        "HELLO!!! Visit www.example.com"
    )

    assert result == "hello visit"


def test_empty_text_cleaning():

    assert clean_text("") == ""


def test_invalid_text():

    with pytest.raises(ValueError):
        clean_text(None)


def test_dataset_loading():

    data = load_dataset()

    assert not data.empty

    assert "text" in data.columns

    assert "label" in data.columns

    assert set(data["label"].unique()) == {
        "spam",
        "ham"
    }
