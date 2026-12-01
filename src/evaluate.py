import pandas as pd
import joblib
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading trained model...")

model = joblib.load("models/sentiment_model.pkl")

print("Loading test dataset...")

X_test = load_npz("dataset/test_tfidf.npz")

test = pd.read_csv("dataset/test_clean.csv")
y_test = test["label"]

print("\nMaking predictions...")

y_pred = model.predict(X_test)

print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nEVALUATION COMPLETED!")
