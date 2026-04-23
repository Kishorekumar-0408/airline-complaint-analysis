import streamlit as st
import joblib
import os
import pandas as pd

st.set_page_config(page_title="Airline AI System", layout="wide")

# -----------------------------
# PATHS
# -----------------------------
MODEL_PATH = "models/ml/model.pkl"
VECTORIZER_PATH = "models/ml/vectorizer.pkl"
SCORES_PATH = "models/ml/model_scores.pkl"

# -----------------------------
# LOAD FILES (SAFE)
# -----------------------------
model = None
vectorizer = None
scores = None

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)

    if os.path.exists(VECTORIZER_PATH):
        vectorizer = joblib.load(VECTORIZER_PATH)

    if os.path.exists(SCORES_PATH):
        scores = joblib.load(SCORES_PATH)

except Exception as e:
    st.error(f"❌ Loading error: {e}")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("✈️ Airline AI System")

page = st.sidebar.radio(
    "Navigate",
    ["Main", "Introduction", "EDA", "Prediction"]
)

# -----------------------------
# MAIN
# -----------------------------
if page == "Main":

    st.title("✈️ Airline Complaint Analysis System")

    st.markdown("### 🚀 Overview")
    st.write("""
    This system is designed to analyze airline customer complaints and predict their severity using Machine Learning and Natural Language Processing (NLP).

    It helps airlines understand customer dissatisfaction and take proactive actions to improve service quality.
    """)

    # -----------------------------
    # FEATURES
    # -----------------------------
    st.markdown("### 🔥 Key Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        - 🤖 **ML-Based Prediction**
        - 🧠 **NLP using TF-IDF**
        - 📊 **EDA Dashboard**
        - ⭐ **Service Rating Input**
        """)

    with col2:
        st.markdown("""
        - 🔍 **Keyword Explanation**
        - 📈 **Model Comparison**
        - 🎯 **Severity Classification**
        - ⚡ **Real-time Prediction**
        """)

    # -----------------------------
    # HOW IT WORKS
    # -----------------------------
    st.markdown("### ⚙️ How It Works")

    st.write("""
    1. User enters a complaint  
    2. Text is processed using TF-IDF  
    3. Machine Learning models analyze the complaint  
    4. Severity is predicted as:
       - 🔴 Critical  
       - 🟡 Medium  
       - 🟢 Low  
    5. Important keywords influencing prediction are displayed  
    """)

    # -----------------------------
    # MODELS USED
    # -----------------------------
    st.markdown("### 🤖 Models Used")

    st.write("""
    - Logistic Regression  
    - Support Vector Machine (SVM)  
    """)

    # -----------------------------
    # DATASET INFO
    # -----------------------------
    st.markdown("### 📂 Dataset")

    st.write("""
    The dataset contains airline customer reviews with ratings and textual feedback.

    - 📝 Review Text  
    - ⭐ Overall Rating  
    """)

    # -----------------------------
    # WHY THIS PROJECT
    # -----------------------------
    st.markdown("### 🎯 Purpose of the Project")

    st.write("""
    This project aims to:

    - Improve customer satisfaction  
    - Identify critical complaints quickly  
    - Assist airlines in decision making  
    - Provide explainable AI insights  
    """)

    # -----------------------------
    # STATUS
    # -----------------------------
    st.markdown("### ✅ System Status")

    if model is not None:
        st.success("Model Loaded Successfully 🚀")
    else:
        st.error("Model Not Loaded ❌")

    # -----------------------------
    # FOOTER
    # -----------------------------
    st.markdown("---")
    st.caption("Developed using Machine Learning + NLP + Streamlit")
# -----------------------------
# INTRO
# -----------------------------
elif page == "Introduction":

    st.title("📘 Introduction")

    # -----------------------------
    # PROJECT INTRO
    # -----------------------------
    st.markdown("### ✈️ Airline Complaint Analysis System")

    st.write("""
    The Airline Complaint Analysis System is an intelligent application designed to analyze customer feedback 
    and predict the severity of complaints using Machine Learning and Natural Language Processing (NLP).

    Airlines receive thousands of complaints daily, making it difficult to manually evaluate and prioritize them. 
    This system automates the process by classifying complaints into different severity levels, helping airlines 
    respond faster and improve customer satisfaction.
    """)

    # -----------------------------
    # PROBLEM STATEMENT
    # -----------------------------
    st.markdown("### ❗ Problem Statement")

    st.write("""
    - Airlines receive large volumes of unstructured customer feedback  
    - Manual analysis is time-consuming and inefficient  
    - Critical complaints may be overlooked  
    - No clear prioritization system exists  

    👉 This project solves these issues using AI-based classification.
    """)

    # -----------------------------
    # OBJECTIVE
    # -----------------------------
    st.markdown("### 🎯 Objective")

    st.write("""
    The main objective of this project is to:

    - Automatically classify airline complaints into severity levels  
    - Identify critical issues quickly  
    - Provide explainable insights using keywords  
    - Improve decision-making for airline services  
    """)

    # -----------------------------
    # TECHNOLOGIES USED
    # -----------------------------
    st.markdown("### 🛠️ Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        - Python  
        - Pandas  
        - NumPy  
        - Scikit-learn  
        """)

    with col2:
        st.markdown("""
        - NLP (TF-IDF)  
        - Streamlit  
        - Matplotlib  
        """)

    # -----------------------------
    # MACHINE LEARNING APPROACH
    # -----------------------------
    st.markdown("### 🤖 Machine Learning Approach")

    st.write("""
    The system uses supervised machine learning models to classify complaints:

    - Logistic Regression  
    - Support Vector Machine (SVM)  

    Text data is converted into numerical form using **TF-IDF Vectorization**, 
    allowing models to understand word importance and patterns.
    """)

    # -----------------------------
    # WORKFLOW
    # -----------------------------
    st.markdown("### ⚙️ System Workflow")

    st.write("""
    1. Data Collection (Airline Reviews Dataset)  
    2. Data Cleaning & Preprocessing  
    3. Feature Extraction using TF-IDF  
    4. Model Training & Evaluation  
    5. Prediction & Visualization in Streamlit  
    """)

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.markdown("### 📊 Output")

    st.write("""
    The system provides:

    - Complaint Severity Prediction (Critical / Medium / Low)  
    - Confidence Score  
    - Keyword-based Explanation  
    - Model Performance Comparison  
    """)

    # -----------------------------
    # IMPORTANCE
    # -----------------------------
    st.markdown("### 🌟 Importance of the Project")

    st.write("""
    - Enhances customer experience  
    - Helps airlines prioritize issues  
    - Reduces manual effort  
    - Provides data-driven insights  
    """)

    # -----------------------------
    # CONCLUSION
    # -----------------------------
    st.markdown("### ✅ Conclusion")

    st.write("""
    This project demonstrates how Machine Learning and NLP can be used to solve real-world problems 
    in the aviation industry. By automating complaint analysis, airlines can respond faster, improve 
    service quality, and enhance overall customer satisfaction.
    """)

    st.markdown("---")
    st.caption("Developed using Machine Learning + NLP + Streamlit")

# -----------------------------
# EDA (MODEL COMPARISON)
# -----------------------------
elif page == "EDA":

    st.title("📊 Exploratory Data Analysis")

    import pandas as pd
    import matplotlib.pyplot as plt
    import os

    DATA_PATH = "data/raw/airline_reviews.csv"

    if not os.path.exists(DATA_PATH):
        st.error("Dataset not found!")
    else:
        df = pd.read_csv(DATA_PATH)

        df = df[['Review', 'Overall_Rating']].copy()

        df["Overall_Rating"] = pd.to_numeric(df["Overall_Rating"], errors="coerce")
        df = df.dropna(subset=["Review", "Overall_Rating"])

        def label_severity(r):
            if r <= 3:
                return "critical"
            elif r <= 6:
                return "medium"
            else:
                return "low"

        df["severity"] = df["Overall_Rating"].apply(label_severity)

        # -----------------------------
        # 1. SEVERITY DISTRIBUTION
        # -----------------------------
        st.subheader("📌 Complaint Severity Distribution")

        severity_counts = df["severity"].value_counts()

        fig1, ax1 = plt.subplots(figsize=(5, 3))
        severity_counts.plot(kind='bar', ax=ax1)
        plt.tight_layout()
        st.pyplot(fig1)

        # -----------------------------
        # 2. RATING DISTRIBUTION
        # -----------------------------
        st.subheader("⭐ Rating Distribution")

        fig2, ax2 = plt.subplots(figsize=(5, 3))
        df["Overall_Rating"].hist(ax=ax2)
        plt.tight_layout()
        st.pyplot(fig2)

        # -----------------------------
        # 3. REVIEW LENGTH ANALYSIS
        # -----------------------------
        st.subheader("📝 Review Length Analysis")

        df["review_length"] = df["Review"].apply(lambda x: len(str(x).split()))

        fig3, ax3 = plt.subplots(figsize=(5, 3))
        df["review_length"].hist(ax=ax3)
        plt.tight_layout()
        st.pyplot(fig3)

        # -----------------------------
        # 4. TOP WORDS
        # -----------------------------
        st.subheader("🔤 Top Frequent Words")

        from collections import Counter
        import re

        words = " ".join(df["Review"]).lower()
        words = re.findall(r'\b\w+\b', words)

        common_words = Counter(words).most_common(10)

        words_df = pd.DataFrame(common_words, columns=["Word", "Count"])

        st.dataframe(words_df)

        fig4, ax4 = plt.subplots(figsize=(5, 3))
        ax4.bar(words_df["Word"], words_df["Count"])
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig4)

        # -----------------------------
        # 5. MODEL PERFORMANCE
        # -----------------------------
        st.subheader("🤖 Model Performance")

        score_path = "models/ml/model_scores.pkl"

        if os.path.exists(score_path):
            import pickle

            try:
                with open(score_path, "rb") as f:
                    scores = pickle.load(f)

                df_scores = pd.DataFrame(scores).T

                st.dataframe(df_scores)

                best_model = df_scores["f1"].idxmax()
                st.success(f"🏆 Best Model: {best_model}")

                st.bar_chart(df_scores)

            except Exception as e:
                st.error(f"Error loading scores: {e}")
        else:
            st.warning("No model scores found. Train model first.")
# -----------------------------
# PREDICTION
# -----------------------------
elif page == "Prediction":

    st.title("🤖 Smart Complaint Analyzer")
    st.caption("AI-powered severity prediction with explainability")

    # -----------------------------
    # INPUT TEXT
    # -----------------------------
    complaint = st.text_area("✍️ Enter Complaint")

    # -----------------------------
    # RATINGS UI (CLEAN)
    # -----------------------------
    st.subheader("⭐ Rate Airline Services")

    col1, col2 = st.columns(2)

    with col1:
        seat = st.slider("Seat Comfort", 1, 5, 3)
        staff = st.slider("Cabin Staff Service", 1, 5, 3)
        food = st.slider("Food & Beverages", 1, 5, 3)
        ground = st.slider("Ground Service", 1, 5, 3)

    with col2:
        entertainment = st.slider("Inflight Entertainment", 1, 5, 3)
        wifi = st.slider("WiFi & Connectivity", 1, 5, 3)
        value = st.slider("Value for Money", 1, 5, 3)

    # -----------------------------
    # OVERALL SCORE
    # -----------------------------
    avg_score = (seat + staff + food + ground + entertainment + wifi + value) / 7
    st.info(f"📊 Overall Service Score: {round(avg_score, 2)} / 5")

    # -----------------------------
    # PREDICT BUTTON
    # -----------------------------
    if st.button("🚀 Predict Severity"):

        if model is None or vectorizer is None:
            st.error("❌ Model not loaded. Train model first.")

        elif complaint.strip() == "":
            st.warning("⚠️ Please enter a complaint.")

        else:
            try:
                # -----------------------------
                # TRANSFORM INPUT
                # -----------------------------
                X = vectorizer.transform([complaint])

                # -----------------------------
                # PREDICTION
                # -----------------------------
                pred = model.predict(X)[0]

                st.success(f"🎯 Predicted Severity: {pred}")

                # -----------------------------
                # CONFIDENCE
                # -----------------------------
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(X).max()
                    st.info(f"📊 Confidence: {prob:.2f}")

                # -----------------------------
                # RATINGS SUMMARY
                # -----------------------------
                st.subheader("📋 Service Ratings Summary")

                st.write({
                    "Seat Comfort": seat,
                    "Staff Service": staff,
                    "Food": food,
                    "Ground Service": ground,
                    "Entertainment": entertainment,
                    "WiFi": wifi,
                    "Value": value
                })

                # -----------------------------
                # KEYWORDS (EXPLAINABILITY)
                # -----------------------------
                st.subheader("🔍 Important Keywords Influencing Prediction")

                import numpy as np
                import pandas as pd

                feature_names = vectorizer.get_feature_names_out()
                input_vec = X.toarray()[0]

                # Top 10 words
                top_indices = np.argsort(input_vec)[-10:][::-1]

                keywords = [
                    (feature_names[i], input_vec[i])
                    for i in top_indices if input_vec[i] > 0
                ]

                if keywords:
                    kw_df = pd.DataFrame(keywords, columns=["Keyword", "Importance"])

                    st.dataframe(kw_df)

                    st.bar_chart(kw_df.set_index("Keyword"))

                else:
                    st.info("No strong keywords detected in input.")

            except Exception as e:
                st.error(f"❌ Prediction error: {e}")