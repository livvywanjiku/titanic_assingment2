"""
feature_engineering.py
-----------------------
Part 2: Feature Engineering  (30 Marks)
Creates derived features, encodes categoricals, and transforms skewed columns.
"""

import pandas as pd
import numpy as np
import re
import os


# ------------------------------------------------------------------
# 1. Derived Features
# ------------------------------------------------------------------

def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """FamilySize and IsAlone."""
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)
    return df


def extract_title(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pull title from Name field (e.g. 'Braund, Mr. Owen Harris' → 'Mr').
    Rare / foreign titles are collapsed to 'Rare' to avoid sparse dummies.
    """
    df = df.copy()

    def _get_title(name):
        m = re.search(r",\s*([^\.]+)\.", str(name))
        return m.group(1).strip() if m else "Unknown"

    df["Title"] = df["Name"].apply(_get_title)

    # Normalise foreign equivalents
    rare_map = {
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Lady": "Rare", "Countess": "Rare", "Capt": "Rare",
        "Col": "Rare", "Don": "Rare", "Dr": "Rare",
        "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
        "Jonkheer": "Rare", "Dona": "Rare",
    }
    df["Title"] = df["Title"].replace(rare_map)

    common = {"Mr", "Miss", "Mrs", "Master"}
    df["Title"] = df["Title"].apply(lambda t: t if t in common else "Rare")
    return df


def extract_deck(df: pd.DataFrame) -> pd.DataFrame:
    """
    First letter of Cabin → Deck (A–G).
    Missing Cabin (77%) → 'Unknown'.
    """
    df = df.copy()
    df["Deck"] = df["Cabin"].apply(
        lambda c: str(c)[0] if pd.notna(c) and str(c)[0].isalpha() else "Unknown"
    )
    return df


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin Age into Child / Teen / Adult / Senior."""
    df = df.copy()
    bins   = [0, 12, 17, 60, 100]
    labels = ["Child", "Teen", "Adult", "Senior"]
    df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)
    return df


def add_fare_per_person(df: pd.DataFrame) -> pd.DataFrame:
    """Fare / FamilySize — corrects for group tickets sharing a fare."""
    df = df.copy()
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Optional interaction features for extra signal."""
    df = df.copy()
    df["Pclass_x_Fare"] = df["Pclass"] * df["Fare"]
    # Title encoded numerically for interaction (Mr=1, Mrs=2, Miss=3, Master=4, Rare=5)
    title_num = {"Mr": 1, "Mrs": 2, "Miss": 3, "Master": 4, "Rare": 5}
    df["Age_x_TitleNum"] = df["Age"] * df["Title"].map(title_num).fillna(1)
    return df


# ------------------------------------------------------------------
# 2. Feature Transformations
# ------------------------------------------------------------------

def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """log1p transform for right-skewed Fare and Age."""
    df = df.copy()
    df["Fare_log"]          = np.log1p(df["Fare"])
    df["FarePerPerson_log"] = np.log1p(df["FarePerPerson"])
    df["Age_log"]           = np.log1p(df["Age"])
    return df


def scale_features(df: pd.DataFrame,
                   cols: list = ("Age", "Fare", "FamilySize", "FarePerPerson")) -> pd.DataFrame:
    """Z-score standardisation — needed for distance-based models (KNN, SVM)."""
    df = df.copy()
    for col in cols:
        if col in df.columns:
            mu, sigma = df[col].mean(), df[col].std()
            if sigma > 0:
                df[f"{col}_scaled"] = (df[col] - mu) / sigma
    return df


# ------------------------------------------------------------------
# 3. Categorical Encoding
# ------------------------------------------------------------------

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode nominal features.
    Pclass is already an ordinal integer — kept as-is.
    """
    df = df.copy()
    ohe_cols = ["Sex", "Embarked", "Title", "Deck", "AgeGroup"]
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=False, dtype=int)
    return df


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

def engineer(cleaned_path: str, output_path: str) -> pd.DataFrame:
    df = pd.read_csv(cleaned_path)
    print(f"[engineer] Input : {df.shape}")

    df = add_family_features(df)
    df = extract_title(df)
    df = extract_deck(df)
    df = add_age_group(df)
    df = add_fare_per_person(df)
    df = add_interaction_features(df)
    df = log_transform(df)
    df = scale_features(df)

    # Drop columns with no predictive value after extraction
    drop_cols = ["Name", "Ticket", "Cabin", "PassengerId"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df = encode_categoricals(df)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[engineer] Shape : {df.shape}")
    print(f"[engineer] Cols  : {list(df.columns)}")
    print(f"[engineer] Saved → {output_path}\n")
    return df


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    engineer(
        cleaned_path = os.path.join(BASE, "data", "train_cleaned.csv"),
        output_path  = os.path.join(BASE, "data", "train_engineered.csv"),
    )
