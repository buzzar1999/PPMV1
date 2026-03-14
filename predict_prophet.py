"""
Predict using the trained Prophet model.
"""
import pickle
from pathlib import Path
import pandas as pd

import config
from data_loader import load_data, prepare_dates
from prophet_data import build_prophet_df


def load_prophet_model():
    """Load saved Prophet model and regressor list."""
    if not config.PROPHET_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Prophet model not found at {config.PROPHET_MODEL_FILE}. Run train_prophet.py first."
        )
    with open(config.PROPHET_MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    with open(config.PROPHET_REGRESSORS_FILE) as f:
        regressor_names = [line.strip() for line in f if line.strip()]
    return model, regressor_names


def predict_prophet(future: pd.DataFrame):
    """
    Predict for a DataFrame with columns: ds, and all regressor names.
    Returns Series of predicted values (yhat).
    """
    model, regressor_names = load_prophet_model()
    needed = ["ds"] + regressor_names
    for c in needed:
        if c not in future.columns:
            raise ValueError(f"Future DataFrame must have column: {c}")
    forecast = model.predict(future[needed])
    return forecast["yhat"]


def predict_from_dataframe(df: pd.DataFrame):
    """
    Build Prophet input from your raw DataFrame and return predictions.
    df must have date + target + categorical columns (same as training).
    """
    prophet_df, regressor_names = build_prophet_df(df)
    return predict_prophet(prophet_df[["ds"] + regressor_names])


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        df = load_data()
        df = prepare_dates(df)
        pred = predict_from_dataframe(df)
        out_path = Path(__file__).resolve().parent / "predictions_prophet.csv"
        pred.to_csv(out_path, header=["predicted_price"])
        print("Predictions saved to", out_path)
    else:
        model, regressors = load_prophet_model()
        print("Regressors:", regressors)
        # Example: need a future df with ds + regressors
        print("Use predict_prophet(future_df) or predict_from_dataframe(df) for batch.")
