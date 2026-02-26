# src/train_model.py

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -------------------------------
# STEP 1: LOAD PROCESSED DATA
# -------------------------------

X_train = joblib.load("data/X_train.pkl")
X_test = joblib.load("data/X_test.pkl")
y_train = joblib.load("data/y_train.pkl")
y_test = joblib.load("data/y_test.pkl")

print("Data loaded successfully")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# -------------------------------
# STEP 2: TRAIN THE MODEL
# -------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel training completed")

# -------------------------------
# STEP 3: MAKE PREDICTIONS
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# STEP 4: EVALUATE THE MODEL
# -------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -------------------------------
# STEP 5: SAVE THE TRAINED MODEL
# -------------------------------

joblib.dump(model, "data/burnout_model.pkl")

print("\nTrained model saved as burnout_model.pkl")