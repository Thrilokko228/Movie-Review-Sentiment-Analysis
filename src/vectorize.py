import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
import joblib
import os

print("Loading cleaned datasets...")

train = pd.read_csv("dataset/train_clean.csv")
test = pd.read_csv("dataset/test_clean.csv")

print("Training reviews:", len(train))
print("Testing reviews:", len(test))

print("\nCreating TF-IDF Vectorizer...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

print("\nLearning vocabulary from training data...")

X_train = vectorizer.fit_transform(train["cleaned_text"])

print("Transforming testing data...")

X_test = vectorizer.transform(test["cleaned_text"])

os.makedirs("models", exist_ok=True)

joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

save_npz("dataset/train_tfidf.npz", X_train)
save_npz("dataset/test_tfidf.npz", X_test)

print("\nTF-IDF PROCESSING COMPLETED!")

print("Training matrix:", X_train.shape)
print("Testing matrix:", X_test.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

print("\nSaved vectorizer and numerical datasets successfully!")
