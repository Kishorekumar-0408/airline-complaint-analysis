import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DATA_PATH = "data/raw/airline_reviews.csv"
MODEL_DIR = "models/ml"

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)

    df = df[['Review', 'Overall_Rating']].dropna()

    return df

# -----------------------------
# CREATE LABELS
# -----------------------------
def label_severity(rating):
    try:
        rating = float(rating)
    except:
        return "medium"

    if rating <= 3:
        return "critical"
    elif rating <= 6:
        return "medium"
    else:
        return "low"

# -----------------------------
# TRAIN MODELS
# -----------------------------
def train_models(df):
    df['severity'] = df['Overall_Rating'].apply(label_severity)

    X = df['Review']
    y = df['severity']

    vectorizer = TfidfVectorizer(max_features=3000)
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "SVM": LinearSVC()
    }

    scores = {}

    best_model = None
    best_f1 = 0

    for name, model in models.items():
        print(f"Training {name}...")

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average='weighted')
        rec = recall_score(y_test, preds, average='weighted')
        f1 = f1_score(y_test, preds, average='weighted')

        scores[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1
        }

        if f1 > best_f1:
            best_f1 = f1
            best_model = model

    # -----------------------------
    # SAVE USING JOBLIB (FIX)
    # -----------------------------
    joblib.dump(best_model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))
    joblib.dump(scores, os.path.join(MODEL_DIR, "model_scores.pkl"))

    print("✅ Models saved successfully!")

# -----------------------------
# RUN
# -----------------------------
def run():
    print("🚀 Training started...")
    df = load_data()
    train_models(df)
    print("🎉 Training completed!")

if __name__ == "__main__":
    run()