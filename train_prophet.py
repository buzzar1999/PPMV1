"""
Train Meta Prophet model on Agmarknet price data.
Uses ds (date), y (target price), and location/commodity as extra regressors.
"""
import pickle
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from data_loader import load_data, prepare_dates
from prophet_data import build_prophet_df


def train_prophet(data_dir: Path = None, test_size: float = 0.2, save: bool = True):
    from prophet import Prophet

    data_dir = data_dir or config.DATA_DIR
    test_size = test_size or config.TEST_SIZE

    print("Loading data from", data_dir)
    df = load_data(data_dir)
    df = prepare_dates(df)

    print("Building Prophet dataset (ds, y, regressors)...")
    prophet_df, regressor_names = build_prophet_df(df)

    # Train/test split by time (last test_size fraction of dates)
    prophet_df = prophet_df.sort_values("ds").reset_index(drop=True)
    n = len(prophet_df)
    split_idx = int(n * (1 - test_size))
    train_df = prophet_df.iloc[:split_idx]
    test_df = prophet_df.iloc[split_idx:]

    print("Training Prophet (regressors: {})...".format(regressor_names))
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        uncertainty_samples=0,  # faster; set to 100+ for intervals
    )
    for col in regressor_names:
        model.add_regressor(col)

    model.fit(train_df)

    # Predict on test period: need future with ds + regressors
    future = test_df[["ds"] + regressor_names].copy()
    forecast = model.predict(future)
    y_pred = forecast["yhat"].values
    y_test = test_df["y"].values

    print("\nTest set metrics:")
    print("  MAE:  ", round(mean_absolute_error(y_test, y_pred), 2))
    print("  RMSE: ", round(mean_squared_error(y_test, y_pred) ** 0.5, 2))
    print("  R²:   ", round(r2_score(y_test, y_pred), 4))

    if save:
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.PROPHET_MODEL_FILE, "wb") as f:
            pickle.dump(model, f)
        with open(config.PROPHET_REGRESSORS_FILE, "w") as f:
            f.write("\n".join(regressor_names))
        print("\nProphet model saved to", config.PROPHET_MODEL_FILE)
        print("Regressor names saved to", config.PROPHET_REGRESSORS_FILE)

    return model, regressor_names, test_df, y_test, y_pred


if __name__ == "__main__":
    train_prophet()
