
from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="SpamMailQoraAI",
    description="""
    # Intelligent Email Spam Detection API

    SpamMailQoraAI uses a trained machine learning model to classify
    email messages as Spam or Not Spam.

    ## Features
    - Subject and body email input
    - Spam probability
    - Classification confidence
    - Model information
    - Health monitoring
    """,
    version="5.0.0",
    contact={
        "name": "SpamMailQoraAI",
    },
)

# Register prediction and system endpoints.
app.include_router(router)


@app.get("/", tags=["System"])
def home():
    return {
        "message": "Welcome to SpamMailQoraAI",
        "version": "5.0.0",
        "documentation": "/docs",
        "health": "/health",
    }
