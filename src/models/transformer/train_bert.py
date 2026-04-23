import torch
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)


def train_bert_model(df):
    # -------------------------------
    # 🔹 Prepare Data
    # -------------------------------
    texts = df["clean_text"].tolist()
    labels = df["severity"].tolist()

    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # -------------------------------
    # ⚡ REDUCE DATA (FAST TRAINING)
    # -------------------------------
    X_train = X_train[:5000]
    y_train = y_train[:5000]

    X_test = X_test[:1000]
    y_test = y_test[:1000]

    # -------------------------------
    # 🔹 Tokenizer
    # -------------------------------
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_encodings = tokenizer(X_train, truncation=True, padding=True)
    test_encodings = tokenizer(X_test, truncation=True, padding=True)

    # -------------------------------
    # 🔹 Dataset Class
    # -------------------------------
    class Dataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

        def __len__(self):
            return len(self.labels)

    train_dataset = Dataset(train_encodings, y_train)
    test_dataset = Dataset(test_encodings, y_test)

    # -------------------------------
    # 🔹 Model
    # -------------------------------
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(label_encoder.classes_)
    )

    # -------------------------------
    # ⚡ FAST TRAINING SETTINGS
    # -------------------------------
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,                 # 🔥 Reduced epochs
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        logging_dir="./logs"
    )

    # -------------------------------
    # 🔹 Trainer
    # -------------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )

    # -------------------------------
    # 🔹 Train
    # -------------------------------
    trainer.train()

    # -------------------------------
    # 🔹 Evaluate
    # -------------------------------
    eval_results = trainer.evaluate()
    print("\n🔥 BERT Evaluation:", eval_results)

    # -------------------------------
    # 💾 Save Model
    # -------------------------------
    model.save_pretrained("models/transformer/bert_model")
    tokenizer.save_pretrained("models/transformer/tokenizer")
    joblib.dump(label_encoder, "models/transformer/label_encoder.pkl")

    return model