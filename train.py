"""
Train the price prediction model and save it to models/.
"""
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from data_loader import load_data, prepare_dates
from features import get_X_y


def train(
    data_dir: Path = None,
    test_size: float = None,
    random_state: int = None,
    save: bool = True,
):
    data_dir = data_dir or config.DATA_DIR
    test_size = test_size if test_size is not None else config.TEST_SIZE
    random_state = random_state if random_state is not None else config.RANDOM_STATE

    print("Loading data from", data_dir)
    df = load_data(data_dir)
    df = prepare_dates(df)

    print("Building features...")
    X, y, feature_names, target_name = get_X_y(df)
    X = X.astype(float).fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print("Training RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nTest set metrics:")
    print("  MAE:  ", round(mean_absolute_error(y_test, y_pred), 2))
    print("  RMSE: ", round(mean_squared_error(y_test, y_pred) ** 0.5, 2))
    print("  R²:   ", round(r2_score(y_test, y_pred), 4))

    if save:
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, config.MODEL_FILE)
        with open(config.FEATURE_NAMES_FILE, "w") as f:
            f.write("\n".join(feature_names))
        print("\nModel saved to", config.MODEL_FILE)
        print("Feature names saved to", config.FEATURE_NAMES_FILE)

    return model, feature_names, X_test, y_test, y_pred


if __name__ == "__main__":
    train()
