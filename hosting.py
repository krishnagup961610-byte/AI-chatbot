import pandas as pd
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
              
import string
import pickle

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Download NLTK data (Run only once)
nltk.download("punkt")
nltk.download("stopwords")

# Load Dataset
df = pd.read_csv("horror.csv")   # Change filename if needed

print(df.info())
print(df.head())

# ---------------------------
# Text Cleaning
# ---------------------------

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = word_tokenize(text)
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# ---------------------------
# TF-IDF Vectorization
# ---------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["clean_text"])
y = df["intent"]

# ---------------------------
# Train Test Split
# ---------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# ---------------------------
# Train Model
# ---------------------------

model = LogisticRegression(max_iter=1000)

# IMPORTANT
model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)

# ---------------------------
# Save Model
# ---------------------------

pickle.dump(model, open("horror_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model Saved Successfully!")

# ---------------------------
# Load Model
# ---------------------------

model = pickle.load(open("horror_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------------------
# Prediction Function
# ---------------------------

def get_response(user_input):

    clean = clean_text(user_input)

    vector = vectorizer.transform([clean])

    intent = model.predict(vector)[0]

    response = df[df["intent"] == intent]["response"].iloc[0]

    return response

# ---------------------------
# Chat Loop
# ---------------------------

print("=" * 50)
print("        ML CHATBOT")
print("=" * 50)

while True:

    user = input("You : ")

    if user.lower() in ["bye", "exit", "quit"]:
        print("Bot : Goodbye!")
        break

    response = get_response(user)

    print("Bot :", response)























