import streamlit as st
import joblib
import os

# ---------- Load Model Safely ----------
base_dir = os.path.dirname(__file__)

model_path = os.path.join(base_dir, "../outputs/model.pkl")
vectorizer_path = os.path.join(base_dir, "../outputs/vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# ---------- Page Config ----------
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="📊",
    layout="centered"
)

# ---------- Title ----------
st.title("📊 Sentiment Analysis Dashboard")
st.markdown("Analyze sentiment of social media text using Machine Learning")

# ---------- Input ----------
user_input = st.text_area("✍️ Enter your text here:")

# ---------- Button ----------
if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        vec = vectorizer.transform([user_input])
        result = model.predict(vec)[0]

        # ---------- Output Styling ----------
        if result == "Positive":
            st.success(f"😊 Sentiment: {result}")
        elif result == "Negative":
            st.error(f"😡 Sentiment: {result}")
        elif result == "Neutral":
            st.info(f"😐 Sentiment: {result}")
        else:
            st.write(f"Sentiment: {result}")