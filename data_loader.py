"""
Load and combine cleaned Agmarknet CSV files from DATA_DIR.
Uses chunked reading for large CSVs to avoid out-of-memory errors.
"""
import pandas as pd
from pathlib import Path

import config


def get_data_files(data_dir: Path = None):
    """Return list of CSV (or similar) files in data directory."""
    data_dir = data_dir or config.DATA_DIR
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    files = list(data_dir.glob("*.csv")) or list(data_dir.glob("*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No CSV or XLSX files in {data_dir}")
    return files


def _read_csv_chunked(filepath: Path, sep: str = ",", **kwargs) -> pd.DataFrame:
    """
    Read CSV in chunks using the Python engine to avoid C tokenizer OOM.
    Slower but much lower memory use for large or messy files.
    """
    chunksize = getattr(config, "CHUNK_SIZE", 25_000)
    max_rows = getattr(config, "MAX_ROWS", None)
    chunks = []
    rows_read = 0

    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            for chunk in pd.read_csv(
                filepath,
                sep=sep,
                encoding=encoding,
                engine="python",
                chunksize=chunksize,
                on_bad_lines="skip",
                **kwargs,
            ):
                chunks.append(chunk)
                rows_read += len(chunk)
                if max_rows is not None and rows_read >= max_rows:
                    excess = rows_read - max_rows
                    if excess > 0:
                        chunks[-1] = chunks[-1].iloc[:-excess]
                    break
            if chunks:
                break
        except Exception:
            chunks.clear()
            rows_read = 0
            continue
    if not chunks:
        raise pd.errors.ParserError(f"Could not read any data from {filepath}")
    return pd.concat(chunks, ignore_index=True)


def load_data(data_dir: Path = None) -> pd.DataFrame:
    """
    Load all cleaned Agmarknet files into a single DataFrame.
    Reads CSV in chunks to avoid out-of-memory; supports .xlsx for smaller files.
    """
    files = get_data_files(data_dir)
    dfs = []
    for f in files:
        if f.suffix.lower() == ".csv":
            try:
                df = _read_csv_chunked(f, sep=",")
            except Exception:
                df = _read_csv_chunked(f, sep="\t")
        else:
            df = pd.read_excel(f)
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    return out


def prepare_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date column and add time-based features."""
    df = df.copy()
    date_col = config.COL_DATE
    if date_col not in df.columns:
        # Try common alternatives
        for c in ["date", "Date", "arrival_date"]:
            if c in df.columns:
                date_col = c
                break
        else:
            return df
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["day_of_week"] = df[date_col].dt.dayofweek
    return df


if __name__ == "__main__":
    df = load_data()
    df = prepare_dates(df)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head())
