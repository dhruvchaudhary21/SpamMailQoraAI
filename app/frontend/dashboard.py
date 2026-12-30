
import os
import requests
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SpamMailQoraAI | Smart Email Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# API CONFIGURATION
# =========================================================

API_URL = os.getenv(
    "SPAMMAILQORA_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

PREDICT_URL = f"{API_URL}/predict"
HEALTH_URL = f"{API_URL}/health"
MODEL_INFO_URL = f"{API_URL}/model-info"


# =========================================================
# PREMIUM DASHBOARD DESIGN
# =========================================================

st.markdown(
    """
    <style>
    /* ---------- GLOBAL ---------- */

    .stApp {
        background: #F5F7FB;
        color: #172033;
    }

    .main .block-container {
        max-width: 1350px;
        padding: 2rem 2.5rem 3rem 2.5rem;
    }

    html, body, [data-testid="stAppViewContainer"] {
        color: #172033;
    }

    h1, h2, h3, h4, h5, h6,
    p, label, li {
        color: #172033;
    }

    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        background: #111C35;
        border-right: 1px solid #263653;
    }

    section[data-testid="stSidebar"] * {
        color: #E8EEFA !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #34435F;
    }

    .sidebar-brand {
        font-size: 23px;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -0.5px;
    }

    .sidebar-caption {
        color: #A8B7D0 !important;
        font-size: 12px;
    }

    .sidebar-status {
        background: #1D2B49;
        border: 1px solid #344563;
        border-radius: 12px;
        padding: 14px;
        margin-top: 10px;
    }

    /* ---------- HEADER ---------- */

    .top-label {
        color: #2563EB !important;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    .hero-title {
        color: #14213D !important;
        font-size: 38px;
        font-weight: 850;
        letter-spacing: -1.5px;
        margin: 5px 0;
    }

    .hero-description {
        color: #64748B !important;
        font-size: 15px;
        margin-bottom: 22px;
    }

    /* ---------- CARDS ---------- */

    .custom-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 17px;
        padding: 22px;
        box-shadow: 0 5px 20px rgba(24, 39, 75, 0.045);
        margin-bottom: 15px;
    }

    .card-heading {
        color: #172554 !important;
        font-size: 19px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .card-description {
        color: #718096 !important;
        font-size: 13px;
    }

    /* ---------- INPUTS ---------- */

    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea {
        background: #FFFFFF !important;
        color: #172033 !important;
        border: 1px solid #D8E0EC !important;
        border-radius: 10px !important;
        font-size: 14px !important;
    }

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.12) !important;
    }

    div[data-testid="stTextInput"] label,
    div[data-testid="stTextArea"] label {
        color: #253858 !important;
        font-weight: 650 !important;
    }

    /* ---------- BUTTONS ---------- */

    .stButton button {
        border-radius: 10px !important;
        min-height: 43px;
        font-weight: 650 !important;
        transition: all 0.2s ease;
    }

    .stButton button[kind="primary"] {
        background: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #2563EB !important;
    }

    .stButton button[kind="primary"]:hover {
        background: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
    }

    .stButton button[kind="secondary"] {
        background: #FFFFFF !important;
        color: #334155 !important;
        border: 1px solid #D8E0EC !important;
    }

    /* ---------- RESULT ---------- */

    .result-box {
        padding: 22px;
        border-radius: 15px;
        margin: 12px 0 18px 0;
    }

    .spam-result {
        background: #FFF1F2;
        border: 1px solid #FECDD3;
        border-left: 6px solid #E11D48;
    }

    .safe-result {
        background: #ECFDF5;
        border: 1px solid #BBF7D0;
        border-left: 6px solid #16A34A;
    }

    .result-heading {
        font-size: 24px;
        font-weight: 850;
        margin-bottom: 5px;
    }

    .spam-heading {
        color: #BE123C !important;
    }

    .safe-heading {
        color: #15803D !important;
    }

    .result-subtitle {
        font-size: 13px;
        color: #64748B !important;
    }

    /* ---------- METRICS ---------- */

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        padding: 17px;
        border-radius: 13px;
        box-shadow: 0 3px 12px rgba(24, 39, 75, 0.035);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B !important;
    }

    div[data-testid="stMetricValue"] {
        color: #1D4ED8 !important;
        font-weight: 800 !important;
    }

    /* ---------- OTHER COMPONENTS ---------- */

    div[data-testid="stAlert"] {
        border-radius: 11px;
    }

    div[data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 12px;
    }

    .section-title {
        color: #172554 !important;
        font-size: 22px;
        font-weight: 800;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    .footer-text {
        color: #94A3B8 !important;
        font-size: 12px;
        text-align: center;
        padding-top: 18px;
    }

    /* ---------- RESPONSIVE ---------- */

    @media (max-width: 768px) {
        .main .block-container {
            padding: 1rem;
        }

        .hero-title {
            font-size: 28px;
        }

        .custom-card {
            padding: 15px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "subject": "",
    "body": "",
    "last_result": None,
    "stats": {
        "total": 0,
        "spam": 0,
        "not_spam": 0,
        "probability_sum": 0.0,
    },
    "model_info": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# API FUNCTIONS
# =========================================================

def get_health():
    try:
        response = requests.get(HEALTH_URL, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None


def get_model_info():
    try:
        response = requests.get(MODEL_INFO_URL, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None


def analyze_email(subject, body):
    payload = {
        "subject": subject,
        "body": body,
    }

    response = requests.post(
        PREDICT_URL,
        json=payload,
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("success") or not isinstance(data.get("result"), dict):
        raise ValueError("Unexpected response received from the backend.")

    return data["result"]


# =========================================================
# ACTIONS
# =========================================================

def clear_email():
    st.session_state.subject = ""
    st.session_state.body = ""
    st.session_state.last_result = None


def reset_statistics():
    st.session_state.stats = {
        "total": 0,
        "spam": 0,
        "not_spam": 0,
        "probability_sum": 0.0,
    }


def record_prediction(result):
    stats = st.session_state.stats

    stats["total"] += 1
    stats["probability_sum"] += float(result["spam_probability"])

    if result["is_spam"]:
        stats["spam"] += 1
    else:
        stats["not_spam"] += 1


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">🛡️ SpamMailQoraAI</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-caption">'
        'INTELLIGENT EMAIL SECURITY'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Workspace")

    st.markdown(
        """
        <div class="sidebar-status">
            <b>📧 Email Analyzer</b><br>
            <span style="font-size:12px;color:#A8B7D0;">
                Analyze suspicious email messages
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    st.markdown("### System Status")

    health = get_health()

    if health:
        st.success("Backend connected")
    else:
        st.error("Backend disconnected")

    st.caption("API: 127.0.0.1:8000")

    st.divider()

    st.markdown("### Quick Links")
    st.markdown(
        "[API Documentation](http://127.0.0.1:8000/docs)"
    )

    st.divider()

    st.caption("SpamMailQoraAI")
    st.caption("Machine Learning Email Security")


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    '<div class="top-label">EMAIL SECURITY PLATFORM</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero-title">Welcome to SpamMailQoraAI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero-description">'
    'Detect suspicious emails using intelligent machine learning. '
    'Analyze messages and review classification results instantly.'
    '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# OVERVIEW METRICS
# =========================================================

stats = st.session_state.stats

total = stats["total"]
spam_count = stats["spam"]
safe_count = stats["not_spam"]

average_probability = (
    stats["probability_sum"] / total
    if total > 0
    else 0
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Emails Analyzed", total)

with col2:
    st.metric("Spam Detected", spam_count)

with col3:
    st.metric("Safe Emails", safe_count)

with col4:
    st.metric(
        "Average Spam Probability",
        f"{average_probability:.1f}%",
    )


# =========================================================
# EMAIL ANALYZER
# =========================================================

st.markdown(
    '<div class="section-title">📨 Email Analysis</div>',
    unsafe_allow_html=True,
)

with st.container(border=True):

    st.markdown(
        '<div class="card-heading">Analyze an email message</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="card-description">'
        'Enter the email details below. Your message will be '
        'processed by the trained SpamMailQoraAI model.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.write("")

    subject = st.text_input(
        "Email Subject",
        placeholder="Enter the email subject...",
        key="subject",
        max_chars=50000,
    )

    body = st.text_area(
        "Email Body",
        placeholder="Paste or type the email content here...",
        height=190,
        key="body",
        max_chars=50000,
    )

    st.caption("Enter at least a subject or an email body.")

    button1, button2, spacer = st.columns([1.5, 1, 2])

    with button1:
        analyze_clicked = st.button(
            "🔍  Analyze Email",
            type="primary",
            use_container_width=True,
        )

    with button2:
        st.button(
            "Clear",
            on_click=clear_email,
            use_container_width=True,
        )


# =========================================================
# PREDICTION PROCESS
# =========================================================

if analyze_clicked:

    if not subject.strip() and not body.strip():

        st.warning("Please enter an email subject or body.")

    else:

        try:
            with st.spinner("Analyzing email..."):

                result = analyze_email(subject, body)

            st.session_state.last_result = result
            record_prediction(result)

            st.toast("Email analysis completed!")

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the FastAPI backend. "
                "Please start the backend first."
            )

        except requests.exceptions.Timeout:

            st.error("The API request timed out. Please try again.")

        except requests.exceptions.HTTPError as error:

            response = error.response

            try:
                detail = response.json().get(
                    "detail",
                    "Prediction request failed.",
                )
            except (ValueError, AttributeError):
                detail = "Prediction request failed."

            st.error(f"Backend error: {detail}")

        except (
            requests.exceptions.RequestException,
            ValueError,
            KeyError,
            TypeError,
        ) as error:

            st.error(f"Prediction error: {error}")


# =========================================================
# RESULT SECTION
# =========================================================

result = st.session_state.last_result

if result:

    st.markdown(
        '<div class="section-title">📊 Analysis Result</div>',
        unsafe_allow_html=True,
    )

    is_spam = bool(result["is_spam"])

    if is_spam:

        st.markdown(
            """
            <div class="result-box spam-result">
                <div class="result-heading spam-heading">
                    🚨 Spam Email Detected
                </div>
                <div class="result-subtitle">
                    The machine learning model classified this message as spam.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.markdown(
            """
            <div class="result-box safe-result">
                <div class="result-heading safe-heading">
                    ✅ Email Looks Safe
                </div>
                <div class="result-subtitle">
                    The machine learning model classified this message as not spam.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Spam Probability",
            f'{float(result["spam_probability"]):.2f}%',
        )

    with result_col2:
        st.metric(
            "Classification Confidence",
            f'{float(result["confidence"]):.2f}%',
        )

    st.write("Spam probability")

    st.progress(
        min(
            max(float(result["spam_probability"]) / 100, 0),
            1,
        )
    )

    st.caption(
        "Confidence is the probability assigned to the predicted class. "
        "It is not a guarantee of correctness."
    )

    with st.expander("View prediction details"):

        st.write("**Prediction:**", result["prediction"])
        st.write("**Model:**", result.get("model", "Trained model"))

        st.write(
            "**Spam probability:**",
            f'{float(result["spam_probability"]):.2f}%',
        )

        st.write(
            "**Confidence:**",
            f'{float(result["confidence"]):.2f}%',
        )


# =========================================================
# ANALYTICS
# =========================================================

st.markdown(
    '<div class="section-title">📈 Classification Analytics</div>',
    unsafe_allow_html=True,
)

analytics_col1, analytics_col2 = st.columns([1.5, 1])

with analytics_col1:

    with st.container(border=True):

        st.markdown("#### Prediction Distribution")

        if total > 0:

            chart_df = pd.DataFrame(
                {
                    "Category": ["Spam", "Not Spam"],
                    "Emails": [spam_count, safe_count],
                }
            )

            st.bar_chart(
                chart_df,
                x="Category",
                y="Emails",
            )

        else:

            st.info("Your prediction chart will appear here.")

with analytics_col2:

    with st.container(border=True):

        st.markdown("#### Statistics Summary")

        st.metric("Total predictions", total)
        st.metric(
            "Spam detection share",
            f"{(spam_count / total * 100):.1f}%" if total else "0%",
        )

        st.button(
            "Reset Statistics",
            on_click=reset_statistics,
            use_container_width=True,
        )


# =========================================================
# MODEL INFORMATION
# =========================================================

st.markdown(
    '<div class="section-title">🤖 Model Information</div>',
    unsafe_allow_html=True,
)

model_col1, model_col2 = st.columns([3, 1])

with model_col1:
    st.markdown(
        '<div class="card-description">'
        'Information about the machine learning model currently '
        'loaded by the FastAPI backend.'
        '</div>',
        unsafe_allow_html=True,
    )

with model_col2:
    refresh_model = st.button(
        "↻ Refresh Model",
        use_container_width=True,
    )

if refresh_model or st.session_state.model_info is None:

    st.session_state.model_info = get_model_info()

model_info = st.session_state.model_info

if model_info:

    info1, info2, info3 = st.columns(3)

    with info1:
        st.metric(
            "Selected Model",
            model_info.get("model_name", "Unknown"),
        )

    with info2:
        st.metric(
            "Algorithm",
            model_info.get("model_type", "Unknown"),
        )

    with info3:
        feature_count = model_info.get("feature_count")

        st.metric(
            "TF-IDF Features",
            feature_count if feature_count is not None else "Unknown",
        )

    with st.expander("View complete model information"):
        st.json(model_info)

else:

    st.warning(
        "Model information is currently unavailable. "
        "Check that the FastAPI backend is running."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        🛡️ SpamMailQoraAI &nbsp; | &nbsp;
        Intelligent Email Security Platform
        <br><br>
        Built with Python · Scikit-learn · FastAPI · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
