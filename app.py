import streamlit as st
import pickle
import pandas as pd
import nltk
import string


from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


nltk.download("stopwords")

# Load Dataset
df = pd.read_csv("horror.csv")

# Load Model & Vectorizer
model = pickle.load(open("horror_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Text Cleaning
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# Response Function
def get_response(user_input):
    clean = clean_text(user_input)
    vector = vectorizer.transform([clean])
    intent = model.predict(vector)[0]

    response = df[df["intent"] == intent]["response"].iloc[0]
    return response

# Streamlit UI
st.set_page_config(page_title="AI Chatbot", page_icon="🤖")

st.title("🤖 AI Chatbot")

user_input = st.text_input("Ask something...")

if st.button("Send"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        response = get_response(user_input)
        st.success(response)