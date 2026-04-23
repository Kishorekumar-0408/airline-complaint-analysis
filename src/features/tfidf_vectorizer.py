from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(max_features=5000):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english"
    )
    return vectorizer