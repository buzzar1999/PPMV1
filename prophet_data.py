"""
Build a Prophet-ready DataFrame (ds, y, + regressors) from Agmarknet data.
Prophet expects columns: ds (datetime), y (target), and optional numeric regressors.
"""
import pandas as pd
import numpy as np

import config
from features import _col_or_none


def get_date_col(df: pd.DataFrame):
    """Return the date column name if present."""
    if config.COL_DATE in df.columns:
        return config.COL_DATE
    for c in ["date", "Date", "arrival_date"]:
        if c in df.columns:
            return c
    return None


def get_target_col(df: pd.DataFrame):
    """Return the target price column name if present."""
    return _col_or_none(
        df, config.TARGET_COLUMN,
        ["Modal_Price", "Min_Price", "Max_Price", "modal_price", "min_price", "max_price"]
    )


def build_prophet_df(df: pd.DataFrame):
    """
    Return (prophet_df, regressor_names).
    prophet_df has columns: ds, y, and one column per regressor (State_code, etc.).
    """
    df = df.copy()
    date_col = get_date_col(df)
    target_col = get_target_col(df)
    if not date_col or not target_col:
        raise ValueError("Need date and target price columns. Check config and CSV headers.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[date_col, target_col])

    out = pd.DataFrame({"ds": df[date_col], "y": df[target_col]})

    cat_candidates = [
        (config.COL_STATE, ["State", "state"]),
        (config.COL_DISTRICT, ["District", "district"]),
        (config.COL_MARKET, ["Market", "market"]),
        (config.COL_COMMODITY, ["Commodity", "commodity"]),
        (config.COL_VARIETY, ["Variety", "variety"]),
    ]
    regressor_names = []
    for default, aliases in cat_candidates:
        c = _col_or_none(df, default, aliases)
        if c is not None:
            code_col = f"{c}_code"
            df[code_col] = pd.Categorical(df[c]).codes
            out[code_col] = df[code_col].values
            regressor_names.append(code_col)

    out = out.dropna()
    return out, regressor_names
