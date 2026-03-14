# Price Prediction Model (PPMV1)

A Python project to train and run a **price prediction model** on cleaned Agmarknet data (e.g. modal/min/max wholesale prices by state, district, market, commodity, date).

## Data

- **Path:** Set in `config.py` → `DATA_DIR`  
  Default: `C:\Users\abhit\Desktop\ENAM Data\Python_Files\agmarknet_output`
- Place your **cleaned CSV (or XLSX) files** in that folder. The loader will combine all `.csv` (or `.xlsx`) files.
- Expected columns (names can be adjusted in `config.py`):
  - **Date:** `Arrival_Date` (or `date` / `Date`)
  - **Location:** `State`, `District`, `Market`
  - **Product:** `Commodity`, `Variety` (optional)
  - **Prices:** `Min_Price`, `Max_Price`, `Modal_Price`  
  The model predicts **Modal_Price** by default; you can change `TARGET_COLUMN` in `config.py`.

## Setup

```bash
cd c:\Users\abhit\Desktop\PPMV1
pip install -r requirements.txt
```

## Usage

### 1. Train the model

```bash
python train.py
```

- Loads all CSVs from `DATA_DIR`, builds date + categorical features, trains a **RandomForestRegressor**, and prints test MAE, RMSE, R².
- Saves the model to `models/price_model.joblib` and feature names to `models/feature_names.txt`.

### 2. Predict

**Batch prediction (all rows in your data):**

```bash
python predict.py batch
```

Writes `predictions.csv` in the project folder.

**Single prediction (example):**

```python
from predict import load_model, predict_single
# Predict using encoded codes (same as in training)
price = predict_single(year=2024, month=3, commodity_code=1, market_code=2)
```

Or predict on a DataFrame with the same schema:

```python
from data_loader import load_data, prepare_dates
from predict import predict_from_dataframe
df = load_data()
df = prepare_dates(df)
pred = predict_from_dataframe(df)
```

### 3. Meta Prophet (time-series model)

You can use **Prophet** for the same dataset: it models trend and seasonality from the date and uses State/Market/Commodity etc. as extra regressors.

**Train Prophet:**

```bash
python train_prophet.py
```

Saves the model to `models/prophet_model.pkl` and regressor names to `models/prophet_regressors.txt`. Train/test split is by time (last 20% of dates).

**Predict with Prophet:**

```bash
python predict_prophet.py batch
```

Writes `predictions_prophet.csv`. In code:

```python
from data_loader import load_data, prepare_dates
from predict_prophet import predict_from_dataframe
df = load_data()
df = prepare_dates(df)
pred = predict_from_dataframe(df)
```

## Project layout

| File / folder   | Purpose |
|-----------------|--------|
| `config.py`     | Data path, column names, target, model paths, train/test split |
| `data_loader.py`| Load and combine CSVs; parse dates and add year/month/day_of_week |
| `features.py`   | Build feature matrix (date + label-encoded State, District, Market, Commodity, Variety) |
| `train.py`      | Train RandomForest, evaluate, save model and feature names |
| `train_prophet.py` | Train Meta Prophet (ds, y, + regressors) |
| `predict.py`    | Load RandomForest and run batch or single prediction |
| `predict_prophet.py` | Load Prophet and run batch prediction |
| `prophet_data.py`   | Build Prophet-ready DataFrame (ds, y, regressors) |
| `models/`       | Saved models and feature/regressor names (created on first train) |
| `requirements.txt` | Python dependencies |

## Customisation

- **Columns:** If your CSVs use different headers, edit the `COL_*` and `TARGET_COLUMN` in `config.py`. `data_loader` and `features` also try common aliases (e.g. `date`, `Date`).
- **Model:** In `train.py` you can replace `RandomForestRegressor` with another regressor (e.g. `GradientBoostingRegressor`, `XGBRegressor`) and tune hyperparameters.
- **Features:** Add lags or rolling stats in `features.py` (e.g. per market+commodity) for better time-series behaviour.
