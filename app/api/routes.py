
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.prediction.predictor import SpamPredictor


app = FastAPI(
    title="SpamMailQora AI API",
    description="Email spam detection API",
    version="1.0.0"
)

predictor = None


class EmailRequest(BaseModel):

    email: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="Email content to classify"
    )


@app.on_event("startup")
def load_prediction_model():

    global predictor

    try:
        predictor = SpamPredictor()

    except Exception as error:
        print(f"Model initialization failed: {error}")


@app.get("/")
def home():

    return {
        "project": "SpamMailQora AI",
        "status": "running",
        "message": "Email spam detection API"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": predictor is not None
    }


@app.post("/predict")
def predict_email(request: EmailRequest):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable. Train the model first."
        )

    try:
        result = predictor.predict(request.email)

        return {
            "success": True,
            "result": result
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Internal prediction error."
        ) from error


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from app.prediction.predictor import SpamPredictor


app = FastAPI(
    title="SpamMailQoraAI API",
    description="Intelligent email spam detection API",
    version="4.0.0",
)

predictor = SpamPredictor()


class EmailRequest(BaseModel):
    email: Optional[str] = Field(default=None, max_length=50000)
    subject: Optional[str] = Field(default=None, max_length=50000)
    body: Optional[str] = Field(default=None, max_length=50000)


@app.get("/")
def home():
    return {
        "message": "Welcome to SpamMailQoraAI",
        "version": "4.0.0",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_email(request: EmailRequest):
    try:
        if request.email is not None:
            if request.subject is not None or request.body is not None:
                raise ValueError(
                    "Send either email or subject/body, not both."
                )

            result = predictor.predict(request.email)

        else:
            result = predictor.predict(
                subject=request.subject,
                body=request.body,
            )

        return {
            "success": True,
            "result": result,
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        )
