"""
feature_selection.py
--------------------
Part 3: Feature Selection  (10 Marks)
Correlation analysis, Random Forest importance ranking, and RFE (extra credit).
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
import os
import warnings
warnings.filterwarnings("ignore")


TARGET = "Survived"


# ------------------------------------------------------------------
# 1. Correlation Analysis
# ------------------------------------------------------------------

def drop_high_correlation(df: pd.DataFrame, threshold: float = 0.95) -> tuple:
    """
    Remove one column from each pair with Pearson |r| > threshold.
    Keeps the one that appears first alphabetically.
    Returns (filtered_df, list_of_dropped_cols).
    """
    feature_cols  = [c for c in df.columns if c != TARGET]
    corr_matrix   = df[feature_cols].corr().abs()
    upper_tri     = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > threshold)]
    df_out  = df.drop(columns=to_drop)
    print(f"[select] Corr-dropped ({len(to_drop)}): {to_drop}")
    return df_out, to_drop


# ------------------------------------------------------------------
# 2. Random Forest Feature Importance
# ------------------------------------------------------------------

def random_forest_importance(df: pd.DataFrame, top_n: int = 20) -> tuple:
    """
    Fit a Random Forest on all remaining features and rank by importance.
    Returns (importance_df, fitted_rf).
    """
    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols].fillna(0)
    y = df[TARGET]

    rf = RandomForestClassifier(n_estimators=300, random_state=42,
                                max_depth=None, n_jobs=-1)
    rf.fit(X, y)

    imp_df = pd.DataFrame({
        "Feature":    feature_cols,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    print(f"\n[select] Top {top_n} by RF importance:")
    print(imp_df.head(top_n).to_string(index=False))
    return imp_df, rf


# ------------------------------------------------------------------
# 3. RFE — Extra Credit
# ------------------------------------------------------------------

def rfe_selection(df: pd.DataFrame, n_features: int = 15) -> list:
    """
    Recursive Feature Elimination using a Random Forest estimator.
    Returns list of selected feature names.
    """
    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols].fillna(0)
    y = df[TARGET]

    estimator = RandomForestClassifier(n_estimators=100, random_state=42)
    rfe = RFE(estimator=estimator, n_features_to_select=n_features, step=2)
    rfe.fit(X, y)

    selected = [f for f, s in zip(feature_cols, rfe.support_) if s]
    print(f"\n[select] RFE selected {len(selected)} features: {selected}")
    return selected


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

def select(engineered_path: str, output_path: str,
           importance_path: str) -> pd.DataFrame:

    df = pd.read_csv(engineered_path)
    print(f"[select] Input shape: {df.shape}")

    # Step 1 – remove redundant correlated features
    df, dropped_corr = drop_high_correlation(df, threshold=0.95)

    # Step 2 – Random Forest importance
    imp_df, rf = random_forest_importance(df, top_n=20)
    os.makedirs(os.path.dirname(os.path.abspath(importance_path)), exist_ok=True)
    imp_df.to_csv(importance_path, index=False)
    print(f"\n[select] Importances saved → {importance_path}")

    # Step 3 – keep features above threshold
    threshold_importance = 0.01
    top_feats   = imp_df[imp_df["Importance"] >= threshold_importance]["Feature"].tolist()
    final_cols  = top_feats + [TARGET]
    final_cols  = [c for c in final_cols if c in df.columns]
    df_selected = df[final_cols]

    # Step 4 – RFE validation (extra credit)
    n_rfe = min(15, len(top_feats))
    rfe_features = rfe_selection(df, n_features=n_rfe)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df_selected.to_csv(output_path, index=False)

    print(f"\n[select] Final feature set ({len(final_cols)-1} features):")
    for f in [c for c in final_cols if c != TARGET]:
        imp = imp_df[imp_df["Feature"] == f]["Importance"].values
        reason = "kept — RF importance {:.4f}".format(imp[0]) if len(imp) else "kept"
        print(f"  + {f:<30} {reason}")
    for f in dropped_corr:
        print(f"  - {f:<30} dropped — high correlation (|r|>0.95)")

    print(f"\n[select] Saved → {output_path}")
    return df_selected


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    select(
        engineered_path = os.path.join(BASE, "data", "train_engineered.csv"),
        output_path     = os.path.join(BASE, "data", "train_selected.csv"),
        importance_path = os.path.join(BASE, "data", "feature_importances.csv"),
    )
