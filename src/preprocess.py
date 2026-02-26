# src/preprocess.py

import pandas as pd
import string
import numpy as np
import joblib

# STEP 1: Load the dataset
df = pd.read_csv("data/burnout_data.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

# 👉 STEP 2: CHECK MISSING VALUES (THIS IS WHERE IT GOES)
print("\nMissing values in each column:")
print(df.isnull().sum())

# Handle missing numerical values
df["avg_work_hours"].fillna(df["avg_work_hours"].mean(), inplace=True)
df["meeting_count"].fillna(df["meeting_count"].median(), inplace=True)
df["task_delay"].fillna(df["task_delay"].median(), inplace=True)

print("\nMissing values after numerical handling:")
print(df.isnull().sum())

# Handle missing text values
df["weekly_text"].fillna("no response provided", inplace=True)

from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()
df["burnout_label"] = label_encoder.fit_transform(df["burnout_level"])

print("\nLabel Encoding Mapping:")
for label, encoded in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)):
    print(f"{label} -> {encoded}")

from sklearn.preprocessing import StandardScaler

numerical_features = df[
    ["avg_work_hours", "meeting_count", "task_delay"]
]

scaler = StandardScaler()
numerical_scaled = scaler.fit_transform(numerical_features)

joblib.dump(scaler, "data/scaler.pkl")

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

df["clean_text"] = df["weekly_text"].apply(clean_text)

print("\nSample cleaned text:")
print(df["clean_text"].head())

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=300)
text_features = tfidf.fit_transform(df["clean_text"]).toarray()

joblib.dump(tfidf, "data/tfidf.pkl")

X = np.hstack((numerical_scaled, text_features))
y = df["burnout_label"]

print("\nFinal feature shape:", X.shape)
print("Target shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

joblib.dump(X_train, "data/X_train.pkl")
joblib.dump(X_test, "data/X_test.pkl")
joblib.dump(y_train, "data/y_train.pkl")
joblib.dump(y_test, "data/y_test.pkl")

print("\nPreprocessing completed and files saved.")