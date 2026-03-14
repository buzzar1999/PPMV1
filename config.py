"""
Configuration for the price prediction model.
Update DATA_DIR to point to your cleaned Agmarknet files.
"""
from pathlib import Path

# Path to cleaned Agmarknet output files (CSV or similar)
DATA_DIR = Path(r"C:\Users\abhit\Desktop\ENAM Data\Python_Files\agmarknet_output")

# Column names (adjust if your cleaned files use different names)
COL_DATE = "Arrival_Date"       # or "date", "Date"
COL_STATE = "State"
COL_DISTRICT = "District"
COL_MARKET = "Market"
COL_COMMODITY = "Commodity"
COL_VARIETY = "Variety"         # optional
COL_MIN_PRICE = "Min_Price"
COL_MAX_PRICE = "Max_Price"
COL_MODAL_PRICE = "Modal_Price"  # primary target for prediction

# Target: which price to predict (Modal_Price, Min_Price, or Max_Price)
TARGET_COLUMN = COL_MODAL_PRICE

# Model output
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_FILE = MODEL_DIR / "price_model.joblib"
FEATURE_NAMES_FILE = MODEL_DIR / "feature_names.txt"
# Prophet
PROPHET_MODEL_FILE = MODEL_DIR / "prophet_model.pkl"
PROPHET_REGRESSORS_FILE = MODEL_DIR / "prophet_regressors.txt"

# Train/test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Large-file loading: Python engine + chunks to avoid C tokenizer OOM
CHUNK_SIZE = 25_000  # rows per chunk (raise to 50_000+ if you have plenty of RAM)
MAX_ROWS = None      # cap total rows (e.g. 500_000) for testing; None = load all
