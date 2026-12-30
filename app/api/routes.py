
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.prediction.predictor import SpamPredictor


router = APIRouter()

# Load the predictor only when an endpoint needs it.
# This allows the health endpoint to respond even if the model file is missing.
_predictor = None


class EmailRequest(BaseModel):
    """Input schema for email classification."""

    email: Optional[str] = Field(
        default=None,
        max_length=50000,
        description="Complete email text (legacy input format).",
    )

    subject: Optional[str] = Field(
        default=None,
        max_length=50000,
        description="Email subject.",
    )

    body: Optional[str] = Field(
        default=None,
        max_length=50000,
        description="Email body.",
    )


def get_predictor() -> SpamPredictor:
    """Load and reuse the trained prediction service."""

    global _predictor

    if _predictor is None:
        try:
            _predictor = SpamPredictor()
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Prediction model is unavailable: {error}",
            ) from error

    return _predictor


@router.get("/health", tags=["System"])
def health_check():
    """Check whether the API is running and whether the model is loaded."""

    return {
        "status": "healthy",
        "service": "SpamMailQoraAI",
        "model_loaded": _predictor is not None,
    }


@router.post("/predict", tags=["Prediction"])
def predict_email(request: EmailRequest):
    """
    Classify an email using the existing trained ML model.

    Supports either:
    - subject + body
    - email (legacy format)
    """

    # Validate which input format was supplied.
    if request.email is not None:
        if request.subject is not None or request.body is not None:
            raise HTTPException(
                status_code=422,
                detail="Send either 'email' or 'subject'/'body', not both.",
            )

        if not request.email.strip():
            raise HTTPException(
                status_code=422,
                detail="Email text cannot be empty.",
            )

    else:
        subject = request.subject or ""
        body = request.body or ""

        if not subject.strip() and not body.strip():
            raise HTTPException(
                status_code=422,
                detail="Provide a non-empty email subject or body.",
            )

    predictor = get_predictor()

    try:
        if request.email is not None:
            result = predictor.predict(request.email)
        else:
            result = predictor.predict(
                subject=request.subject,
                body=request.body,
            )

        return {
            "success": True,
            "result": {
                "prediction": result["prediction"],
                "is_spam": result["is_spam"],
                "spam_probability": result["spam_probability"],
                "confidence": result["confidence"],
                "model": result.get("model", "Trained model"),
            },
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except (RuntimeError, OSError) as error:
        raise HTTPException(
            status_code=500,
            detail="The prediction could not be completed.",
        ) from error


@router.get("/model-info", tags=["Model"])
def model_info():
    """Return information about the currently loaded ML model."""

    predictor = get_predictor()

    model = predictor.model
    vectorizer = predictor.vectorizer

    classes = [
        str(label) for label in getattr(model, "classes_", [])
    ]

    feature_count = getattr(vectorizer, "max_features", None)

    if feature_count is None:
        vocabulary = getattr(vectorizer, "vocabulary_", None)
        if vocabulary is not None:
            feature_count = len(vocabulary)

    return {
        "model_name": predictor.model_name,
        "model_type": type(model).__name__,
        "vectorizer_type": type(vectorizer).__name__,
        "classes": classes,
        "feature_count": feature_count,
        "probability_supported": callable(
            getattr(model, "predict_proba", None)
        ),
    }
