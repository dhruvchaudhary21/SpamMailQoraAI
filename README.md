# SpamMailQora AI

An AI-powered email spam detection system built using Python and Machine Learning.

## Project Overview

SpamMailQora AI classifies email messages into two categories:

- Spam
- Ham (Legitimate Email)

## Technology Stack

- Python
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Pandas
- FastAPI
- Streamlit
- Joblib

## Project Architecture

- Dataset Module
- Preprocessing Module
- Machine Learning Module
- Prediction Module
- REST API Module
- Frontend Dashboard

## Installation

```bash
git clone <your-repository-url>
cd SpamMailQoraAI

python -m venv venv
```

Activate virtual environment:

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install pytest
```

## Train Model

```bash
python -m app.main
```

## Start API

```bash
uvicorn app.api.routes:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

## Start Frontend

Open another terminal:

```bash
streamlit run app/frontend/dashboard.py
```

## Run Tests

```bash
python -m pytest -v
```

## Current Status

Phase 1: Project Foundation and Basic Spam Classification.

## Disclaimer

This is an educational machine learning prototype. Its starter dataset is small and is not suitable for production email filtering.

## Phase 2: Dataset Engineering and Text Preprocessing

### Dataset

SpamMailQora AI uses the publicly available Enron-Spam email dataset.

Dataset source:
https://github.com/MWiechmann/enron_spam_data

### Dataset Processing

- Load email messages using Pandas.
- Identify missing values.
- Remove duplicate email/label pairs.
- Normalize spam and ham labels.
- Clean HTML, URLs, punctuation and whitespace.
- Convert email messages into lowercase.

### Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency).

Configuration:
- Maximum features: 10,000
- N-gram range: (1, 2)
- Training/testing split: 80/20
- Random state: 42

TF-IDF is fitted only on the training dataset.

### Generated Artifacts

- TF-IDF vectorizer
- Training and testing datasets
- Sparse TF-IDF feature matrices
- Training and testing labels
- Preprocessing metadata

### Run Phase 2

```bash
python scripts/prepare_dataset.py
python -m app.preprocessing.pipeline
python -m pytest -v
```

### Current Project Status

Phase 1: Project Foundation and Basic Spam Classification.

Phase 2: Dataset Engineering and Text Preprocessing.
