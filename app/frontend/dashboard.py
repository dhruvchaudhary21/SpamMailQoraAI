
import streamlit as st
import requests


API_URL = "http://127.0.0.1:8000/predict"


st.set_page_config(
    page_title="SpamMailQora AI",
    page_icon="📧",
    layout="centered"
)


st.title("📧 SpamMailQora AI")

st.subheader("Intelligent Email Spam Detection")

st.write(
    "Enter an email message to check whether "
    "it is spam or legitimate."
)


email_text = st.text_area(
    "Email Content",
    placeholder="Paste your email message here...",
    height=200
)


if st.button("Analyze Email", type="primary"):

    if not email_text.strip():

        st.warning("Please enter an email message.")

    else:

        try:

            with st.spinner("Analyzing email..."):

                response = requests.post(
                    API_URL,
                    json={"email": email_text},
                    timeout=15
                )

            if response.status_code == 200:

                result = response.json()["result"]

                st.divider()

                if result["is_spam"]:

                    st.error("🚨 Spam Email Detected")

                else:

                    st.success("✅ Legitimate Email")

                st.metric(
                    "Prediction Confidence",
                    f"{result['confidence']}%"
                )

                st.write(
                    "Classification:",
                    result["prediction"].upper()
                )

            else:

                st.error(
                    f"API error: {response.text}"
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to API. "
                "Please start the FastAPI server first."
            )

        except requests.exceptions.RequestException as error:

            st.error(f"Request failed: {error}")
