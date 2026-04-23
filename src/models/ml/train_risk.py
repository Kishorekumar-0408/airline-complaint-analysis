import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scipy.sparse import hstack

from src.features.tfidf_vectorizer import build_tfidf


def train_risk_model(df):
    y = df["risk"]

    # Text
    X_text = df["clean_text"]
    vectorizer = build_tfidf()
    X_text_vec = vectorizer.fit_transform(X_text)

    # Numeric
    numeric_cols = [
        "Seat Comfort",
        "Cabin Staff Service",
        "Food & Beverages",
        "Ground Service",
        "Value for Money"
    ]

    numeric_cols = [col for col in numeric_cols if col in df.columns]
    X_numeric = df[numeric_cols].fillna(0)

    scaler = StandardScaler()
    X_numeric_scaled = scaler.fit_transform(X_numeric)

    X_combined = hstack([X_text_vec, X_numeric_scaled])

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Model
    model = LogisticRegression(max_iter=200, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n🔹 Risk Classification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nROC-AUC:", roc_auc_score(y_test, y_prob))

    # Save
    joblib.dump(model, "models/ml/risk_model.pkl")
    joblib.dump(vectorizer, "models/ml/risk_tfidf.pkl")
    joblib.dump(scaler, "models/ml/risk_scaler.pkl")

    return model