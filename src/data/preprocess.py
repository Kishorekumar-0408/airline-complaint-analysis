def create_severity_label(row):
    rating = row.get("Overall_Rating", 0)
    recommended = str(row.get("Recommended", "")).lower()

    # Convert safely
    try:
        rating = float(rating)
    except:
        rating = 0

    # Better balanced rules
    if rating <= 2:
        return "critical"
    elif rating <= 4:
        return "high"
    elif rating <= 6:
        return "medium"
    else:
        return "low"


def create_risk_label(row):
    rating = row.get("Overall_Rating", 0)
    recommended = str(row.get("Recommended", "")).lower()

    if rating <= 4 or recommended == "no":
        return 1
    return 0


def add_labels(df):
    df["severity"] = df.apply(create_severity_label, axis=1)
    df["risk"] = df.apply(create_risk_label, axis=1)
    return df