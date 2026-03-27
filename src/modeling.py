from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_repeat_donor_model(df: pd.DataFrame, model_path: Path, random_state: int = 42) -> dict:
    """
    Train a classification model to predict repeat donors and save it.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Modelin girdilerinde ay bilgisini kullanmak için donation_date'ten ay çıkarıyoruz.
    model_df = df.copy()
    model_df["donation_month"] = model_df["donation_date"].dt.month

    # Feature'lar: yaş + şehir + bağış tutarı + tür + ödeme + kampanya + ay
    feature_columns = [
        "age",
        "city",
        "donation_amount",
        "donation_type",
        "payment_method",
        "campaign_name",
        "donation_month",
    ]
    target_column = "is_repeat_donor"

    X = model_df[feature_columns]
    y = model_df[target_column]

    numeric_features = ["age", "donation_amount", "donation_month"]
    categorical_features = ["city", "donation_type", "payment_method", "campaign_name"]

    # Numeric: ölçekleme, Categorical: one-hot encoding
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=220, random_state=random_state)),
        ]
    )

    # Eğitim/test ayrımı: sınıf dengesini bozmamak için stratify kullanıyoruz.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model_pipeline.fit(X_train, y_train)
    y_pred = model_pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    with open(model_path, "wb") as model_file:
        pickle.dump(model_pipeline, model_file)

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix,
        "model_path": str(model_path),
    }
