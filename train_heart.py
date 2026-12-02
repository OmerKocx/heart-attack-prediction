import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

TARGET = "Heart Attack Risk"
DROP_COLS = ["Patient ID", "Country", "Continent", "Hemisphere", "Income", "Blood Pressure"]


def load_and_clean(path):
    df = pd.read_csv(path)

    # "120/80" -> two numeric columns
    bp = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df["BP_Systolic"] = bp[0]
    df["BP_Diastolic"] = bp[1]

    df["Sex"] = df["Sex"].map({"Female": 0, "Male": 1})
    df["Diet"] = df["Diet"].map({"Healthy": 0, "Average": 1, "Unhealthy": 2})

    df = df.drop(columns=DROP_COLS).dropna()
    return df


def train(path):
    df = load_and_clean(path)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    print(f"ROC AUC: {roc_auc_score(y_test, proba):.3f}")
    print(classification_report(y_test, proba >= 0.5, digits=3))

    return model, X.columns


def predict_risk(model, feature_columns, patient):
    """patient: dict with the same feature names used in training."""
    row = pd.DataFrame([patient])[feature_columns]
    return float(model.predict_proba(row)[0, 1])


if __name__ == "__main__":
    data_path = sys.argv[1]
    model, cols = train(data_path)

    example = {
        "Age": 55, "Sex": 1, "Cholesterol": 240, "Heart Rate": 75,
        "Diabetes": 0, "Family History": 1, "Smoking": 1, "Obesity": 1,
        "Alcohol Consumption": 0, "Exercise Hours Per Week": 2.0, "Diet": 1,
        "Previous Heart Problems": 0, "Medication Use": 0, "Stress Level": 6,
        "Sedentary Hours Per Day": 8.0, "BMI": 29.5, "Triglycerides": 180,
        "Physical Activity Days Per Week": 2, "Sleep Hours Per Day": 6,
        "BP_Systolic": 138, "BP_Diastolic": 88,
    }
    print(f"\nExample patient risk: {predict_risk(model, cols, example):.1%}")
