"""Phase 0: clean, label and split KuaiRand-Pure; write parquet files and a summary CSV.

Run from python/:  uv run python scripts/prepare_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from recsys.config import PROCESSED_DIR, RESULTS_DIR
from recsys.data import load_random, load_standard, read_raw


def summarize(name: str, df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("split", sort=False)
    out = pd.DataFrame({
        "log": name,
        "rows": g.size(),
        "users": g["user_id"].nunique(),
        "items": g["video_id"].nunique(),
        "first_date": g["date"].min(),
        "last_date": g["date"].max(),
        "positive_rate": g["label"].mean().round(4),
        "like_rate": g["is_like"].mean().round(4),
        "long_view_rate": g["long_view"].mean().round(4),
        "click_rate": g["is_click"].mean().round(4),
    })
    return out.reset_index()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    std = load_standard()
    rnd = load_random()
    std.to_parquet(PROCESSED_DIR / "log_standard.parquet", index=False)
    rnd.to_parquet(PROCESSED_DIR / "log_random.parquet", index=False)
    for name in ("users", "videos_basic", "videos_stats"):
        read_raw(name).to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)

    summary = pd.concat([summarize("standard", std), summarize("random", rnd)], ignore_index=True)
    summary.to_csv(RESULTS_DIR / "phase0_data_summary.csv", index=False)
    print(summary.to_string(index=False))

    # Cold-start check: how much of each eval split is covered by training users/items.
    train = std[std["split"] == "train"]
    tu, ti = set(train["user_id"]), set(train["video_id"])
    for name, df in (("standard", std), ("random", rnd)):
        for split in ("valid", "test"):
            part = df[df["split"] == split]
            if len(part):
                print(f"{name}/{split}: rows with seen user {part['user_id'].isin(tu).mean():.3f}, "
                      f"seen item {part['video_id'].isin(ti).mean():.3f}")


if __name__ == "__main__":
    main()
