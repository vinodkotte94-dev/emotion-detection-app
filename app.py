import streamlit as st
import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

nltk.download('stopwords')
nltk.download('wordnet')

# Load dataset
data = pd.read_csv("mental_health_dataset.csv")

# Preprocessing tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(words)

data['clean_text'] = data['text'].apply(preprocess)

# TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean_text'])
y = data['label']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# Streamlit UI
st.title("🧠 Advanced Emotion Detection App")
st.write("Model Accuracy:", round(accuracy * 100, 2), "%")

user_input = st.text_area("Enter your feelings here:")

if st.button("Predict Emotion"):
    if user_input.strip() != "":
        clean_input = preprocess(user_input)
        vector_input = vectorizer.transform([clean_input])

        prediction = model.predict(vector_input)[0]
        probabilities = model.predict_proba(vector_input)[0]

        st.subheader("Predicted Emotion:")
        st.success(prediction.upper())

        st.subheader("Confidence Percentage:")
        for label, prob in zip(model.classes_, probabilities):
            st.write(f"{label.upper()} : {round(prob * 100, 2)}%")
    else:
        st.warning("Please enter some text.")