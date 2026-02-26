# src/predict.py

import joblib
import numpy as np
import string

from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------------------
# STEP 1: LOAD TRAINED MODEL
# -------------------------------

model = joblib.load("data/burnout_model.pkl")

print("Model loaded successfully")

# -------------------------------
# STEP 2: NLP PREPROCESSING SETUP
# -------------------------------

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

# -------------------------------
# STEP 3: LOAD PREPROCESSING OBJECTS
# -------------------------------

scaler = joblib.load("data/scaler.pkl")
tfidf = joblib.load("data/tfidf.pkl")

# -------------------------------
# STEP 4: NEW INPUT DATA (SIMULATION)
# -------------------------------

new_text = "I feel exhausted and mentally drained every day"
avg_work_hours = 54
meeting_count = 18
task_delay = 4

# -------------------------------
# STEP 5: PREPROCESS INPUT
# -------------------------------

cleaned_text = clean_text(new_text)
text_vector = tfidf.transform([cleaned_text]).toarray()

numerical_data = np.array([[avg_work_hours, meeting_count, task_delay]])
numerical_scaled = scaler.transform(numerical_data)

X_new = np.hstack((numerical_scaled, text_vector))

# -------------------------------
# STEP 6: MAKE PREDICTION
# -------------------------------

prediction = model.predict(X_new)[0]

# -------------------------------
# STEP 7: DECODE PREDICTION
# -------------------------------

label_map = {
    0: "High Burnout Risk",
    1: "Low Burnout Risk",
    2: "Medium Burnout Risk"
}

print("\nPredicted Burnout Level:", label_map[prediction])