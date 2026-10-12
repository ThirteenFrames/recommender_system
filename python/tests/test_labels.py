import pandas as pd

from recsys.data import assign_split, clean_log
from recsys.labels import label


def test_label_is_like_or_long_view():
    df = pd.DataFrame({"is_like": [0, 1, 0, 1], "long_view": [0, 0, 1, 1], "play_time_ms": [5000] * 4})
    assert label(df).tolist() == [0, 1, 1, 1]


def test_play_time_alone_is_negative():
    df = pd.DataFrame({"is_like": [0], "long_view": [0], "play_time_ms": [60_000]})
    assert label(df).tolist() == [0]


def test_clean_log_dedups_on_key_and_sorts_by_time():
    df = pd.DataFrame({
        "user_id": [1, 1, 2], "video_id": [9, 9, 9], "time_ms": [200, 200, 100],
        "is_like": [0, 1, 0], "long_view": [0, 0, 1],
    })
    out = clean_log(df)
    assert out["time_ms"].tolist() == [100, 200]
    assert out["label"].tolist() == [1, 0]  # first row per key kept


def test_split_boundaries():
    s = assign_split(pd.Series([20220408, 20220421, 20220422, 20220428, 20220429, 20220508]))
    assert s.tolist() == ["train", "train", "valid", "valid", "test", "test"]
