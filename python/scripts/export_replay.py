"""Phase 3: write the event-replay file the Go simulator reads.

data/processed/replay.csv holds every cleaned view from both logs (standard and random
exposure), merged and sorted by time: the real activity stream each user produced. Random
exposures are included because they were real views in the user's feed. Cleaning (dedup)
stays in Python (recsys/data.py) so Go never re-implements it.

Columns: time_ms, user_id, video_id, log, split, and the reaction columns the simulator
turns into action events (see docs/DATA.md, "Event formats").

Run from python/:  uv run python scripts/export_replay.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from recsys.config import PROCESSED_DIR
from recsys.data import load_processed

REACTIONS = ["is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "long_view",
             "is_profile_enter", "play_time_ms"]
OUT = PROCESSED_DIR / "replay.csv"


def main() -> None:
    std = load_processed("log_standard").assign(log="standard")
    rnd = load_processed("log_random").assign(log="random")
    cols = ["time_ms", "user_id", "video_id", "log", "split", *REACTIONS]
    df = pd.concat([std[cols], rnd[cols]], ignore_index=True)
    before = len(df)
    # A view in both logs would be the same event twice; the key identifies a view.
    df = df.drop_duplicates(subset=["user_id", "video_id", "time_ms"], keep="first")
    df = df.sort_values(["time_ms", "user_id", "video_id"], kind="stable")
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(df):,} views ({before - len(df)} cross-log duplicates dropped), "
          f"{pd.to_datetime(df['time_ms'].min(), unit='ms')} .. {pd.to_datetime(df['time_ms'].max(), unit='ms')}")
    print(df["log"].value_counts().to_string())


if __name__ == "__main__":
    main()
