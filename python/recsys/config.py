"""Paths and the time split. Every offline script imports these instead of hard-coding them."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw" / "KuaiRand-Pure" / "data"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RESULTS_DIR = REPO_ROOT / "results"

RAW_FILES = {
    "standard_early": "log_standard_4_08_to_4_21_pure.csv",
    "standard_late": "log_standard_4_22_to_5_08_pure.csv",
    "random": "log_random_4_22_to_5_08_pure.csv",
    "users": "user_features_pure.csv",
    "videos_basic": "video_features_basic_pure.csv",
    "videos_stats": "video_features_statistic_pure.csv",
}

# Split by time, never randomly. Dates are inclusive, as yyyymmdd ints (KuaiRand's `date` column).
SPLITS = {
    "train": (20220408, 20220421),
    "valid": (20220422, 20220428),
    "test": (20220429, 20220508),
}
