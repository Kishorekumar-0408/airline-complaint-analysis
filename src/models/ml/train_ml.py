import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score


def train_ml_models(df):

    print("🔹 Training ML Models...")

    # ---------------------------
    # TEXT + LABEL
    # ---------------------------
    X = df["Review"]
    y = df["severity"]

    # ---------------------------
    # TF-IDF
    # ---------------------------
    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    # ---------------------------
    # SPLIT
    # ---------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    # ---------------------------
    # MODELS
    # ---------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC()
    }

    scores = {}
    best_model = None
    best_f1 = 0

    for name, model in models.items():

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")

        scores[name] = [acc, prec, rec, f1]

        print(f"\n{name} Report:")
        print(classification_report(y_test, y_pred))

        # select best model
        if f1 > best_f1:
            best_f1 = f1
            best_model = model

    # ---------------------------
    # SAVE MODELS
    # ---------------------------
    os.makedirs("models/ml", exist_ok=True)

    joblib.dump(best_model, "models/ml/model.pkl")
    joblib.dump(vectorizer, "models/ml/vectorizer.pkl")
    joblib.dump(scores, "models/ml/model_scores.pkl")

    print("✅ ML Models Saved Successfully!")

    return scores