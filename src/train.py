import pandas as pd
import joblib
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
import os
import time

print("Loading training data...")

X_train = load_npz("dataset/train_tfidf.npz")

train = pd.read_csv("dataset/train_clean.csv")
y_train = train["label"]

print("Training features:", X_train.shape)
print("Training labels:", y_train.shape)

print("\nCreating Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    solver="liblinear",
    C=1.0
)

print("\nTraining started...")
start = time.time()

model.fit(X_train, y_train)

end = time.time()

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")

print("\nMODEL TRAINING COMPLETED!")
print("Training time:", round(end - start, 2), "seconds")
print("Training accuracy:", round(model.score(X_train, y_train) * 100, 2), "%")
print("Model saved: models/sentiment_model.pkl")
