
import joblib
from preprocessing import clean_text

# 1. Load trained model
print("Loading sentiment model...")
model = joblib.load("models/sentiment_model.pkl")

# 2. Load TF-IDF vectorizer
print("Loading TF-IDF vectorizer...")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# 3. Set classification threshold
THRESHOLD = 0.60

print("\n===== MOVIE REVIEW SENTIMENT ANALYZER =====")
print("Classification Threshold:", THRESHOLD * 100, "%")
print("Type 'exit' to stop.")

# 4. Accept reviews continuously
while True:

    review = input("\nEnter movie review: ").strip()

    if review.lower() == "exit":
        print("\nThank you for using the analyzer!")
        break

    if not review:
        print("Please enter a valid movie review.")
        continue

    # 5. Clean the review
    cleaned_review = clean_text(review)

    # 6. Convert text into TF-IDF features
    features = vectorizer.transform([cleaned_review])

    # 7. Calculate probabilities
    probabilities = model.predict_proba(features)[0]

    negative_probability = probabilities[0]
    positive_probability = probabilities[1]

    # 8. Apply 60% classification threshold
    if positive_probability >= THRESHOLD:
        sentiment = "POSITIVE"
        confidence = positive_probability * 100
    else:
        sentiment = "NEGATIVE"
        confidence = negative_probability * 100

    # 9. Display results
    print("\n========== PREDICTION RESULT ==========")

    print("Predicted Sentiment:", sentiment)

    print("Positive Probability:",
          round(positive_probability * 100, 2), "%")

    print("Negative Probability:",
          round(negative_probability * 100, 2), "%")

    print("Prediction Confidence:",
          round(confidence, 2), "%")

    print("Classification Threshold:",
          THRESHOLD * 100, "%")

    print("=======================================")
