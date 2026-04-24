"""
data_cleaning.py
----------------
Part 1: Data Cleaning  (10 Marks)
Handles missing values, outliers, and data consistency for the Titanic dataset.
"""

import pandas as pd
import numpy as np
import os


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


# ------------------------------------------------------------------
# 1. Missing Value Handling
# ------------------------------------------------------------------

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Column-level strategy:
      Age      (177 missing / 19.9%) → median imputation + Age_Missing indicator
      Embarked (  2 missing /  0.2%) → mode imputation ('S')
      Cabin    (687 missing / 77.1%) → too sparse to use directly;
                                        extract Deck letter first, then drop
      Fare     (  0 missing in train) → median fill as safeguard for test set
    """
    df = df.copy()

    # Age
    df["Age_Missing"] = df["Age"].isna().astype(int)
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Embarked
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Fare (safety net)
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # Cabin – keep for Deck extraction in feature_engineering.py
    return df


# ------------------------------------------------------------------
# 2. Outlier Handling
# ------------------------------------------------------------------

def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fare: cap at 99th percentile (max raw value is $512; luxury tickets
          would heavily skew distance-based models).
    Age:  already sensible after imputation; clip to [0, 80] for safety.
    """
    df = df.copy()
    fare_cap = df["Fare"].quantile(0.99)
    df["Fare"] = df["Fare"].clip(upper=fare_cap)
    df["Age"]  = df["Age"].clip(lower=0, upper=80)
    return df


# ------------------------------------------------------------------
# 3. Data Consistency
# ------------------------------------------------------------------

def fix_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Standardise Sex to lowercase strip (already clean in Kaggle data,
      but defensive coding handles any future inconsistencies).
    - Remove duplicate rows.
    - Ensure Pclass is integer.
    """
    df = df.copy()
    df["Sex"]    = df["Sex"].str.lower().str.strip()
    df           = df.drop_duplicates()
    df["Pclass"] = df["Pclass"].astype(int)
    return df


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

def clean(raw_path: str, output_path: str) -> pd.DataFrame:
    df = load_data(raw_path)
    print(f"[clean] Loaded  : {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"[clean] Missing before:\n{df.isnull().sum()[df.isnull().sum()>0]}\n")

    df = fix_consistency(df)
    df = handle_missing_values(df)
    df = handle_outliers(df)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)

    remaining = df.isnull().sum()
    remaining = remaining[remaining > 0]
    print(f"[clean] Remaining nulls (Cabin is kept for Deck extraction):")
    print(remaining if len(remaining) else "  none (excl. Cabin)")
    print(f"[clean] Saved   → {output_path}\n")
    return df


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clean(
        raw_path    = os.path.join(BASE, "data", "train.csv"),
        output_path = os.path.join(BASE, "data", "train_cleaned.csv"),
    )
