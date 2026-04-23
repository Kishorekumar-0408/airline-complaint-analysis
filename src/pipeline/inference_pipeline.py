import joblib
import numpy as np
from scipy.sparse import hstack
from src.explainability.explainer import MLExplainer


class Predictor:
    def __init__(self):
        self.model = joblib.load("models/ml/logistic_regression_model.pkl")
        self.vectorizer = joblib.load("models/ml/tfidf.pkl")
        self.numeric_cols = joblib.load("models/ml/numeric_cols.pkl")

        self.explainer = MLExplainer(self.model, self.vectorizer)

    def predict(self, text: str, ratings=None):
        text_vec = self.vectorizer.transform([text])

        if ratings is None:
            ratings = [0] * len(self.numeric_cols)

        # Ensure correct length
        if len(ratings) != len(self.numeric_cols):
            raise ValueError(f"Expected {len(self.numeric_cols)} ratings, got {len(ratings)}")

        numeric = np.array(ratings).reshape(1, -1)

        final_input = hstack([text_vec, numeric])

        pred = self.model.predict(final_input)[0]
        prob = self.model.predict_proba(final_input).max()

        # 🔥 FIX: pass ratings to explainer
        explanation = self.explainer.explain(text, ratings)

        return {
            "severity": pred,
            "confidence": float(prob),
            "explanation": explanation
        }