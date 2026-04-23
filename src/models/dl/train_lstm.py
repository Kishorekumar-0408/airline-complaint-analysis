import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences 
def train_lstm_model(df):
    X = df["clean_text"]
    y = df["severity"]

    # -------------------------------
    # 🔹 Encode labels
    # -------------------------------
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # -------------------------------
    # 🔹 Tokenization
    # -------------------------------
    tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
    tokenizer.fit_on_texts(X)

    sequences = tokenizer.texts_to_sequences(X)

    max_len = 100
    X_padded = pad_sequences(sequences, maxlen=max_len, padding="post")

    # -------------------------------
    # 🔹 Train-Test Split
    # -------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_padded, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    # -------------------------------
    # 🔹 Build LSTM Model
    # -------------------------------
    model = Sequential([
        Embedding(input_dim=10000, output_dim=128, input_length=max_len),
        LSTM(64, return_sequences=False),
        Dropout(0.5),
        Dense(32, activation="relu"),
        Dense(len(label_encoder.classes_), activation="softmax")
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    # -------------------------------
    # 🔹 Train
    # -------------------------------
    history = model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=32,
        validation_data=(X_test, y_test)
    )

    # -------------------------------
    # 🔹 Evaluate
    # -------------------------------
    loss, acc = model.evaluate(X_test, y_test)
    print(f"\nLSTM Accuracy: {acc:.4f}")

    # -------------------------------
    # 💾 Save Artifacts
    # -------------------------------
    model.save("models/dl/lstm_model.h5")
    joblib.dump(tokenizer, "models/dl/tokenizer.pkl")
    joblib.dump(label_encoder, "models/dl/label_encoder.pkl")

    return model