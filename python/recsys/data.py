"""Load, clean, label and split the KuaiRand-Pure logs."""

import pandas as pd

from .config import PROCESSED_DIR, RAW_DIR, RAW_FILES, SPLITS
from .labels import label

KEY = ["user_id", "video_id", "time_ms"]


def read_raw(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / RAW_FILES[name])


def clean_log(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate views, sort by event time and attach the label.

    The raw standard logs contain ~22k exact duplicate rows and ~1.5k more rows that share
    (user_id, video_id, time_ms) but differ in other fields. A view is identified by that key
    (the simulator derives request_id from it), so keep the first row per key.
    """
    df = df.drop_duplicates(subset=KEY, keep="first")
    df = df.sort_values(["time_ms", "user_id", "video_id"], kind="stable").reset_index(drop=True)
    df["label"] = label(df)
    return df


def assign_split(dates: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=dates.index, dtype="string")
    for name, (lo, hi) in SPLITS.items():
        out[(dates >= lo) & (dates <= hi)] = name
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} rows fall outside every split")
    return out


def load_standard() -> pd.DataFrame:
    df = pd.concat([read_raw("standard_early"), read_raw("standard_late")], ignore_index=True)
    df = clean_log(df)
    df["split"] = assign_split(df["date"])
    return df


def load_random() -> pd.DataFrame:
    """Random-exposure log: an extra, fairer evaluation set. Never train on it."""
    df = clean_log(read_raw("random"))
    df["split"] = assign_split(df["date"])
    return df


def load_processed(name: str) -> pd.DataFrame:
    """Read a parquet file written by scripts/prepare_data.py, e.g. "log_standard"."""
    return pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
