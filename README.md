# SpamMailQoraAI 📧

### Intelligent Machine Learning-Based Email Spam Detection System

SpamMailQoraAI is a machine learning-based email classification system that analyzes email content and predicts whether a message is **Spam** or **Not Spam**.

The project combines Natural Language Processing (NLP), TF-IDF feature extraction, machine learning algorithms, a REST API and an interactive dashboard to provide an understandable email classification workflow.

> **Project status:** Academic and portfolio project. Production readiness and real-world performance have not been established.

---

## 🚀 Project Objective

The primary objective of SpamMailQoraAI is to develop an intelligent email spam detection system that can:

- Automatically classify emails as spam or legitimate.
- Process and clean email text.
- Extract meaningful textual features using TF-IDF.
- Apply machine learning classification algorithms.
- Generate spam probability and prediction confidence.
- Provide predictions through a REST API.
- Offer an interactive dashboard for users.
- Evaluate model performance using standard classification metrics.

---

## ✨ Key Features

### 1. Email Preprocessing
- Convert text into lowercase.
- Remove HTML tags.
- Remove URLs and email addresses.
- Remove unnecessary punctuation.
- Normalize whitespace.
- Handle empty and invalid inputs.

### 2. Machine Learning Classification
- Multinomial Naive Bayes.
- Logistic Regression.
- TF-IDF feature extraction.
- Model comparison and selection.

### 3. Intelligent Prediction
- Spam and legitimate email classification.
- Spam probability.
- Prediction confidence.
- Suspicious keyword indicators.
- Support for email subject and body.

### 4. REST API
- FastAPI-based backend.
- Email prediction endpoint.
- Health-check endpoint.
- Model information endpoint.
- Automatic API documentation.

### 5. Interactive Dashboard
- Email subject and body input.
- One-click spam analysis.
- Prediction results.
- Spam probability and confidence.
- Model information.
- Prediction statistics.

### 6. Testing
- Pytest unit tests.
- Text preprocessing tests.
- Prediction tests.
- Input validation tests.
- API and performance tests as implemented and verified.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Scikit-learn | Machine learning |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| TF-IDF | Text feature extraction |
| Multinomial Naive Bayes | Classification |
| Logistic Regression | Classification |
| FastAPI | REST API |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |
| Pytest | Automated testing |
| Git and GitHub | Version control |

---

## 🏗️ System Architecture

```text
                 USER
                   |
                   v
          Streamlit Dashboard
                   |
                   v
             FastAPI Backend
                   |
                   v
            Prediction Service
                   |
                   v
           Email Preprocessing
                   |
                   v
             TF-IDF Vectorizer
                   |
                   v
          Trained ML Classifier
                   |
                   v
           Prediction Result
                   |
          +--------+--------+
          |                 |
          v                 v
        SPAM             NOT SPAM
          |                 |
          +--------+--------+
                   |
                   v
           Dashboard Result
```

### Processing Workflow

1. The user enters an email subject and body.
2. The application validates the input.
3. The preprocessing module cleans the email text.
4. The TF-IDF vectorizer converts text into numerical features.
5. The trained classifier predicts the email category.
6. The prediction service calculates the available probability and confidence values.
7. The result is returned through the API.
8. The dashboard displays the classification result.

---

## 📂 Project Structure

```text
SpamMailQoraAI/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── dataset/
│   │   ├── __init__.py
│   │   └── dataset_loader.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── text_cleaner.py
│   │   └── pipeline.py
│   │
│   ├── ml_model/
│   │   └── spam_classifier.py
│   │
│   ├── prediction/
│   │   └── predictor.py
│   │
│   ├── api/
│   │   └── routes.py
│   │
│   └── frontend/
│       └── dashboard.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── emails.csv
│
├── models/
│   └── preprocessing/
│
├── scripts/
│   └── prepare_dataset.py
│
├── tests/
│   ├── test_basic.py
│   ├── test_preprocessing.py
│   └── test_intelligent_detection.py
│
├── pytest.ini
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.10 or later.
- Git.
- VS Code or another Python IDE.

### Step 1: Clone the repository

```bash
git clone https://github.com/dhruvchaudhary21/SpamMailQoraAI.git
cd SpamMailQoraAI
```

### Step 2: Create a virtual environment

Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Execution

### Step 1: Prepare the dataset

Run the dataset preparation script:

```bash
python scripts/prepare_dataset.py
```

### Step 2: Run preprocessing

```bash
python -c "from app.preprocessing.pipeline import run_preprocessing; run_preprocessing()"
```

### Step 3: Train machine learning models

```bash
python -c "from app.ml_model.spam_classifier import train_and_evaluate; print(train_and_evaluate())"
```

> Run these commands according to the actual function names and signatures in your installed project. Training requires the configured dataset.

### Step 4: Start FastAPI

```bash
uvicorn app.main:app --reload
```

API server:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

ReDoc documentation:

```text
http://127.0.0.1:8000/redoc
```

### Step 5: Start Streamlit dashboard

Open another terminal, activate the virtual environment and run:

```bash
streamlit run app/frontend/dashboard.py
```

Open the local Streamlit URL displayed in your terminal.

---

## 🔌 API Documentation

The following endpoints are provided by the intended Phase 5 API design. Verify them against the running application.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application welcome |
| GET | `/health` | Health check |
| POST | `/predict` | Predict email category |
| GET | `/model-info` | Model information |

### Example: Email Prediction

**Endpoint**

```http
POST /predict
```

**Request body**

```json
{
  "subject": "Congratulations! You won a prize",
  "body": "Click here to claim your free reward."
}
```

**Illustrative response format**

```json
{
  "success": true,
  "result": {
    "prediction": "Spam",
    "is_spam": true,
    "spam_probability": 98.5,
    "confidence": 98.5,
    "model": "Logistic Regression"
  }
}
```

> This response is an example of the expected format, not a measured prediction from the trained model.

---

## 🧪 Testing

The project uses Pytest for automated testing.

Run all tests:

```bash
python -m pytest -v
```

Run tests with coverage:

```bash
python -m pytest --cov=app --cov-report=term-missing
```

Run tests with detailed output:

```bash
python -m pytest -v -s
```

### Verified Test Results

The following results were obtained from the project's Phase 7 test run:

| Metric | Result |
|---|---:|
| Tests collected | 26 |
| Tests passed | 26 |
| Tests failed | 0 |
| Test execution time | 3.55 seconds |
| Overall code coverage | 27% |

**Coverage limitation:** API routes, the main application, ML training module and preprocessing pipeline were not covered by this test run.

---

## 📊 Model Evaluation

The classifiers are intended to be evaluated using the following metrics:

| Metric | Actual result |
|---|---|
| Accuracy | Not yet verified |
| Precision | Not yet verified |
| Recall | Not yet verified |
| F1-score | Not yet verified |
| False positives | Not yet measured |
| False negatives | Not yet measured |
| Prediction latency | Not yet measured |

### Evaluation Metrics

**Accuracy**

Measures the proportion of correctly classified emails.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

**Precision**

Measures how many emails predicted as spam were actually spam.

\[
Precision=\frac{TP}{TP+FP}
\]

**Recall**

Measures how many actual spam emails were correctly detected.

\[
Recall=\frac{TP}{TP+FN}
\]

**F1-score**

Balances precision and recall.

\[
F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}
\]

Where:

- TP: True Positive
- TN: True Negative
- FP: False Positive
- FN: False Negative

---

## 🧠 Machine Learning Algorithms

### 1. TF-IDF

Term Frequency–Inverse Document Frequency converts email text into numerical features.

It gives higher importance to words that are relevant to a document but less common across the complete collection.

### 2. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

\[
P(C|X)=\frac{P(X|C)P(C)}{P(X)}
\]

It is commonly used for text classification because it works efficiently with word-frequency features.

### 3. Logistic Regression

Logistic Regression estimates the probability that an email belongs to a particular class.

\[
P(y=1|x)=\frac{1}{1+e^{-(w^Tx+b)}}
\]

It is a useful classification baseline and can provide probability estimates when configured appropriately.

---

## ⏱️ Time and Space Complexity

Let:

- \(N\) = number of training emails.
- \(V\) = vocabulary size.
- \(L\) = number of tokens in an email.
- \(K\) = number of nonzero TF-IDF features for an email.

| Component | Complexity |
|---|---|
| Basic text cleaning | \(O(L)\) |
| Sparse TF-IDF transformation | Depends on tokenization and vocabulary lookup; approximately \(O(L)\) for tokenization and lookup |
| Naive Bayes prediction | \(O(KC)\) |
| Logistic Regression prediction | \(O(KC)\) |
| Storing sparse TF-IDF data | \(O(\text{nnz})\) |
| Model inference memory | Depends on vocabulary and learned model parameters |

Here, \(C\) is the number of classes and `nnz` is the number of nonzero matrix entries.

Training complexity depends on the dataset, feature sparsity, solver and number of iterations. It should be measured rather than represented by one universal formula.

---

## 💼 Resume Project Description

**SpamMailQoraAI — Intelligent Email Spam Detection System**

Developed a machine learning-based email spam detection application using Python, Scikit-learn and Natural Language Processing.

- Implemented email preprocessing and TF-IDF feature extraction.
- Developed spam classification using Multinomial Naive Bayes and Logistic Regression.
- Built reusable prediction services supporting email subject and body analysis.
- Integrated a REST API using FastAPI.
- Developed an interactive Streamlit dashboard for email analysis.
- Created automated unit tests using Pytest.

**Tech Stack:** Python, Scikit-learn, NLP, TF-IDF, Pandas, NumPy, FastAPI, Streamlit, Pytest, Git and GitHub.

---

## 🔮 Future Improvements

1. Increase test coverage across API, training and preprocessing modules.
2. Evaluate the model on a larger and more diverse email dataset.
3. Add cross-validation and hyperparameter tuning.
4. Improve detection of phishing and sophisticated spam.
5. Add explainable AI for feature-level prediction insights.
6. Introduce model versioning and reproducible training.
7. Add monitoring for prediction latency and classification errors.
8. Develop authentication and rate limiting for API access.
9. Add Docker-based deployment.
10. Explore transformer-based NLP models.

---

## 👨‍💻 Author

**Dhruv Chaudhary**

B.Tech Computer Science and Engineering

GitHub: [@dhruvchaudhary21](https://github.com/dhruvchaudhary21)

Project Repository: [SpamMailQoraAI](https://github.com/dhruvchaudhary21/SpamMailQoraAI)

---

## 📄 License

This project is intended for educational, learning and portfolio purposes. Add a LICENSE file to the repository if you wish to distribute it under a specific open-source license.

---

⭐ If you find this project useful, consider starring the repository!