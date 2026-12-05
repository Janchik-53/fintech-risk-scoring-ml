import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from src.from_scratch.preprocessing import CustomStandardScaler


def clean_home_credit_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "DAYS_EMPLOYED" in df.columns:
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    return df


def get_feature_groups(X: pd.DataFrame):
    ord_cols = [c for c in ["NAME_EDUCATION_TYPE"] if c in X.columns]
    target_cols = [
        c for c in ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"] if c in X.columns
    ]

    cat_all = X.select_dtypes(include=["object", "category"]).columns.tolist()
    ohe_cols = [c for c in cat_all if c not in ord_cols + target_cols]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    return num_cols, ord_cols, ohe_cols, target_cols


def build_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    num_cols, ord_cols, ohe_cols, target_cols = get_feature_groups(X_sample)

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", CustomStandardScaler()),
    ])

    ord_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant", fill_value="Secondary / secondary special"
            ),
        ),
        (
            "encoder",
            OrdinalEncoder(
                categories=[[
                    "Lower secondary",
                    "Secondary / secondary special",
                    "Incomplete higher",
                    "Higher education",
                    "Academic degree",
                ]],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
        ("scaler", CustomStandardScaler()),
    ])

    ohe_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        (
            "encoder",
            OneHotEncoder(
                drop="first", handle_unknown="ignore", sparse_output=False
            ),
        ),
    ])

    target_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", TargetEncoder(cv=5, smooth="auto", random_state=42)),
        ("scaler", CustomStandardScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("ord", ord_pipeline, ord_cols),
            ("ohe", ohe_pipeline, ohe_cols),
            ("target", target_pipeline, target_cols),
        ],
        remainder="drop",
    )