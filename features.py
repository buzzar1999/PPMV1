"""
Feature engineering for price prediction.
Builds numeric and categorical features from Agmarknet columns.
"""
import pandas as pd
import numpy as np

import config


def _col_or_none(df: pd.DataFrame, name: str, aliases: list = None) -> str | None:
    """Return column name if present in df, else try aliases."""
    if name in df.columns:
        return name
    for a in aliases or []:
        if a in df.columns:
            return a
    return None


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build feature matrix for prediction.
    - Uses date-derived features (year, month, day_of_week) if present.
    - Encodes categoricals (State, District, Market, Commodity, Variety).
    - Drops rows with missing target.
    """
    df = df.copy()
    target_col = _col_or_none(
        df, config.TARGET_COLUMN,
        ["Modal_Price", "Min_Price", "Max_Price", "modal_price", "min_price", "max_price"]
    )
    if not target_col:
        raise ValueError("Target price column not found. Check config.COL_* and your CSV headers.")

    df = df.dropna(subset=[target_col])
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col])

    # Categorical columns (use whatever exists)
    cat_candidates = [
        (config.COL_STATE, ["State", "state"]),
        (config.COL_DISTRICT, ["District", "district"]),
        (config.COL_MARKET, ["Market", "market"]),
        (config.COL_COMMODITY, ["Commodity", "commodity"]),
        (config.COL_VARIETY, ["Variety", "variety"]),
    ]
    cat_cols = []
    for default, aliases in cat_candidates:
        c = _col_or_none(df, default, aliases)
        if c is not None:
            cat_cols.append(c)

    # Encode categoricals (label encoding for tree-friendly models)
    for c in cat_cols:
        df[f"{c}_code"] = pd.Categorical(df[c]).codes

    # Numeric feature list: date-derived + encoded categoricals
    num_cols = [c for c in ["year", "month", "day_of_week"] if c in df.columns]
    feat_cols = num_cols + [f"{c}_code" for c in cat_cols]

    # Optional: lag/rolling if we have sorted dates (per market/commodity)
    # Here we keep it simple; you can add lags in a separate step.
    X = df[feat_cols].copy()
    X["target"] = df[target_col].values
    X["_row_index"] = np.arange(len(X))

    return X, df[target_col], feat_cols, target_col


def get_X_y(df: pd.DataFrame):
    """Return (X, y, feature_names, target_name) after build_features."""
    X, y, feat_cols, target_name = build_features(df)
    X = X.drop(columns=["target", "_row_index"], errors="ignore")
    return X, y, feat_cols, target_name
