import streamlit as st
import os
import pickle
import re
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Customer Sentiment Analyzer",
    layout="wide"
)

# =====================================================
# GLOBAL OFF-WHITE THEME + BLACK TEXT + ANIMATIONS
# =====================================================
st.markdown("""
<style>

/* GLOBAL BACKGROUND */
html, body, .stApp {
    background-color: #f7f8fa !important;
    color: #000000 !important;
}

/* FORCE ALL TEXT BLACK */
h1, h2, h3, h4, h5, h6,
p, span, label, div,
textarea, input, button {
    color: #000000 !important;
}

/* INPUTS */
textarea, input {
    background-color: #ffffff !important;
    border-radius: 10px !important;
    border: 1px solid #ccc !important;
}

/* BUTTON */
button {
    background-color: #ffffff !important;
    border-radius: 10px !important;
    border: 1px solid #ccc !important;
    font-weight: 600 !important;
}
button:hover {
    background-color: #f1f3f5 !important;
}



/* TITLE */
.title {
    text-align: center;
    font-weight: 700;
}

/* EMOJI ANIMATIONS */
.emoji-box {
    text-align: center;
    margin-top: 40px;
    animation: fadeIn 0.6s ease-in-out;
}

.emoji {
    font-size: 90px;
    animation: pulse 1.4s infinite;
}

.emoji-negative {
    animation: shake 0.8s infinite;
}

.emoji-neutral {
    animation: float 2s infinite;
}

@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.15); }
    100% { transform: scale(1); }
}

@keyframes shake {
    0% { transform: translateX(0); }
    25% { transform: translateX(-6px); }
    50% { transform: translateX(6px); }
    75% { transform: translateX(-6px); }
    100% { transform: translateX(0); }
}

@keyframes float {
    0% { transform: translateY(0); }
    50% { transform: translateY(-12px); }
    100% { transform: translateY(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

.confidence {
    text-align: center;
    font-size: 18px;
    margin-top: 12px;
    font-weight: 600;
}

.placeholder {
    text-align: center;
    margin-top: 120px;
    color: #888 !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# NLP RESOURCES
# =====================================================
@st.cache_resource
def load_nlp_resources():
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer

stop_words, lemmatizer = load_nlp_resources()

# =====================================================
# PREPROCESS FUNCTION
# =====================================================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

# =====================================================
# LOAD MODEL
# =====================================================
MODEL_DIR = "model"

@st.cache_resource
def load_model_artifacts():
    with open(os.path.join(MODEL_DIR, "sentiment_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model_artifacts()

# =====================================================
# HEADER
# =====================================================
st.markdown("<h2 class='title'>📊 Customer Review Sentiment Analysis</h2>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;'>Business-ready sentiment insights with interactive feedback</p>",
    unsafe_allow_html=True
)

# =====================================================
# TWO COLUMN LAYOUT
# =====================================================
left_col, right_col = st.columns([1, 1])

# ================= LEFT CARD: USER INPUT =================
with left_col:
    st.markdown("<h3>User Input</h3>", unsafe_allow_html=True)

    review = st.text_area(
        "Enter customer review:",
        height=220,
        placeholder="Example: The product quality is excellent but delivery was delayed."
    )

    analyze = st.button("🔍 Analyze Sentiment")



# ================= RIGHT CARD: OUTPUT =================
with right_col:
    st.markdown("<h3>Sentiment Output</h3>", unsafe_allow_html=True)

    if analyze:
        if review.strip() == "":
            st.warning("⚠️ Please enter a review.")
        else:
            clean_review = preprocess_text(review)
            vector = vectorizer.transform([clean_review])

            prediction = model.predict(vector)[0]
            confidence = np.max(model.predict_proba(vector))

            if prediction == "positive":
                st.markdown("""
                    <div class="emoji-box">
                        <div class="emoji">😊✨</div>
                        <h3>Positive Sentiment</h3>
                    </div>
                """, unsafe_allow_html=True)

            elif prediction == "negative":
                st.markdown("""
                    <div class="emoji-box">
                        <div class="emoji emoji-negative">😠⚠️</div>
                        <h3>Negative Sentiment</h3>
                    </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown("""
                    <div class="emoji-box">
                        <div class="emoji emoji-neutral">😐💭</div>
                        <h3>Neutral Sentiment</h3>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown(
                f"<div class='confidence'>Confidence: {confidence:.2%}</div>",
                unsafe_allow_html=True
            )
    else:
        st.markdown(
            "<div class='placeholder'>Result will appear here after analysis</div>",
            unsafe_allow_html=True
        )



# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<hr>
<p style="text-align:center;">
Business Value: Analyze customer emotions, detect dissatisfaction early,
and support data-driven product improvements.
</p>
""", unsafe_allow_html=True)



