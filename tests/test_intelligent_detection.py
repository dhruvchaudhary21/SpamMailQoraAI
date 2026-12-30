
import numpy as np
import pytest

from app.prediction.predictor import SpamPredictor


class FakeVectorizer:
    def transform(self, texts):
        return texts


class FakeModel:
    classes_ = np.array(["ham", "spam"])

    def predict(self, features):
        text = features[0].lower()

        if "prize" in text or "winner" in text:
            return np.array(["spam"])

        return np.array(["ham"])

    def predict_proba(self, features):
        text = features[0].lower()

        if "prize" in text or "winner" in text:
            return np.array([[0.08, 0.92]])

        return np.array([[0.95, 0.05]])


@pytest.fixture
def predictor():
    return SpamPredictor(
        model=FakeModel(),
        vectorizer=FakeVectorizer(),
    )


def test_spam_prediction(predictor):
    result = predictor.predict(
        subject="Congratulations!",
        body="You are a winner. Claim your prize now."
    )

    assert result["prediction"] == "Spam"
    assert result["is_spam"] is True
    assert result["spam_probability"] == 92.0


def test_not_spam_prediction(predictor):
    result = predictor.predict(
        subject="Meeting schedule",
        body="Please find the meeting details attached."
    )

    assert result["prediction"] == "Not Spam"
    assert result["is_spam"] is False
    assert result["spam_probability"] == 5.0


def test_subject_and_body_are_combined(predictor):
    result = predictor.predict(
        subject="Congratulations",
        body="You are our winner."
    )

    assert result["is_spam"] is True


def test_old_email_interface_still_works(predictor):
    result = predictor.predict(
        "Congratulations, you are a winner!"
    )

    assert result["is_spam"] is True


def test_empty_email_is_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(subject=" ", body=" ")


def test_invalid_subject_is_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(subject=123, body="Hello")


def test_empty_email_text_is_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict("")


def test_suspicious_keywords_are_returned(predictor):
    result = predictor.predict(
        subject="Free gift card",
        body="Click here to claim your prize."
    )

    assert "free" in result["suspicious_keywords"]
    assert "click here" in result["suspicious_keywords"]
    assert "claim now" not in result["suspicious_keywords"]


def test_keyword_indicators_are_not_model_explanations(predictor):
    result = predictor.predict(
        subject="Urgent meeting",
        body="Please review the attached schedule."
    )

    assert "not explanations" in result["indicator_note"]
