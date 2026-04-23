import re
import pandas as pd

def clean_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+", "", text)       # remove URLs
    text = re.sub(r"<.*?>", "", text)         # remove HTML
    text = re.sub(r"[^a-zA-Z\s]", "", text)   # remove special chars
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df["Review_Title"] = df["Review_Title"].fillna("")
    df["Review"] = df["Review"].fillna("")

    # ✅ FIX: Convert ratings to numeric
    df["Overall_Rating"] = pd.to_numeric(df["Overall_Rating"], errors="coerce")

    # Fill missing ratings with median (good practice)
    df["Overall_Rating"] = df["Overall_Rating"].fillna(df["Overall_Rating"].median())

    # Combine text
    df["full_review"] = df["Review_Title"] + " " + df["Review"]
    df["clean_text"] = df["full_review"].apply(clean_text)

    return df