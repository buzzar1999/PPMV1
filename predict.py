"""
Load the trained model and predict prices for new data or a single sample.
"""
import joblib
from pathlib import Path
import pandas as pd
import numpy as np

import config
from data_loader import load_data, prepare_dates
from features import get_X_y


def load_model():
    """Load saved model and feature names."""
    if not config.MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found at {config.MODEL_FILE}. Run train.py first."
        )
    model = joblib.load(config.MODEL_FILE)
    with open(config.FEATURE_NAMES_FILE) as f:
        feature_names = [line.strip() for line in f if line.strip()]
    return model, feature_names


def predict_from_dataframe(df: pd.DataFrame):
    """
    Predict prices for a DataFrame with same schema as training data.
    Returns Series of predicted prices (same index as df where possible).
    """
    from features import build_features

    model, feature_names = load_model()
    X, y, feat_cols, _ = build_features(df)
    X = X.drop(columns=["target", "_row_index"], errors="ignore")
    X = X.reindex(columns=feature_names, fill_value=0).astype(float)
    return pd.Series(model.predict(X), index=df.index[: len(X)])


def predict_single(
    year: int = None,
    month: int = None,
    day_of_week: int = None,
    state_code: int = 0,
    district_code: int = 0,
    market_code: int = 0,
    commodity_code: int = 0,
    variety_code: int = 0,
):
    """
    Predict price for one row given feature codes.
    Use same encoding as in training (e.g. from your DataFrame's *_code columns).
    """
    model, feature_names = load_model()
    row = {
        "year": year or 2024,
        "month": month or 1,
        "day_of_week": day_of_week or 0,
        "State_code": state_code,
        "District_code": district_code,
        "Market_code": market_code,
        "Commodity_code": commodity_code,
        "Variety_code": variety_code,
    }
    # Only include features that exist
    x = np.array([[row.get(k, 0) for k in feature_names]])
    return float(model.predict(x)[0])


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        # Predict on full dataset
        df = load_data()
        df = prepare_dates(df)
        pred = predict_from_dataframe(df)
        out_path = Path(__file__).resolve().parent / "predictions.csv"
        pred.to_csv(out_path, header=["predicted_price"])
        print("Predictions saved to", out_path)
    else:
        # Single prediction example
        model, names = load_model()
        print("Feature names:", names)
        p = predict_single(year=2024, month=3, commodity_code=1, market_code=2)
        print("Example prediction:", p)
