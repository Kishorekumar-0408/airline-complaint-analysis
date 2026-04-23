import numpy as np
from scipy.sparse import hstack


class MLExplainer:
    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer
        self.feature_names = vectorizer.get_feature_names_out()

    def explain(self, text, numeric_features, top_n=10):
        # Transform text
        text_vec = self.vectorizer.transform([text])

        # Combine with numeric features (VERY IMPORTANT FIX)
        numeric = np.array(numeric_features).reshape(1, -1)
        final_input = hstack([text_vec, numeric])

        # Get model coefficients
        if hasattr(self.model, "coef_"):
            coefs = self.model.coef_

            # Predict class using FULL input
            pred_class = self.model.predict(final_input)[0]
            class_index = list(self.model.classes_).index(pred_class)

            weights = coefs[class_index]

            # Only consider TEXT features for explanation
            indices = text_vec.nonzero()[1]

            word_scores = []
            for i in indices:
                word = self.feature_names[i]
                score = weights[i]
                word_scores.append((word, score))

            # Sort by importance
            word_scores = sorted(word_scores, key=lambda x: abs(x[1]), reverse=True)

            return word_scores[:top_n]

        return []