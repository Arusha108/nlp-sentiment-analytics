import streamlit as st
import joblib
from src.text_processor import clean_text

st.set_page_config(page_title="Text Analytics Engine", layout="wide")
st.title("🧠 Intelligent Text Analytics & Sentiment Engine")

@st.cache_resource
def load_pipeline():
    return joblib.load("nlp_pipeline.pkl")

try:
    pipeline = load_pipeline()
except FileNotFoundError:
    st.error("Model file not found. Please run 'python train.py' in your terminal first.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    st.header("🔮 Sentiment Prediction")
    user_input = st.text_area("Paste a product review here:")
    
    if st.button("Analyze Text"):
        if user_input.strip():
            cleaned = clean_text(user_input)
            prediction = pipeline.predict_sentiment([cleaned])[0]
            
            if prediction == 1:
                st.success("🎉 Sentiment: POSITIVE")
            else:
                st.error("🚨 Sentiment: NEGATIVE")
        else:
            st.warning("Please type some text first.")

with col2:
    st.header("📊 Discovered Dataset Themes")
    st.write("Themes automatically extracted by the unsupervised machine learning model:")
    
    topics = pipeline.get_top_words_per_topic(n_top_words=6)
    for topic_num, words in topics.items():
        st.subheader(f"📍 {topic_num}")
        st.info(f"Keywords: {', '.join(words)}")