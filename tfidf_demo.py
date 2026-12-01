from sklearn.feature_extraction.text import TfidfVectorizer

# Three sample movie reviews
reviews = [
    "this movie is excellent",
    "this movie is terrible",
    "this movie is amazing"
]

# Create TF-IDF object
vectorizer = TfidfVectorizer()

# Convert text into numerical values
tfidf_matrix = vectorizer.fit_transform(reviews)

# Display vocabulary
print("WORDS:")
print(vectorizer.get_feature_names_out())

# Display numerical representation
print("\nTF-IDF MATRIX:")
print(tfidf_matrix.toarray())

# Display matrix dimensions
print("\nMATRIX SHAPE:")
print(tfidf_matrix.shape)
