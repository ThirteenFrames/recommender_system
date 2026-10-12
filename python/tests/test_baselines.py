import numpy as np
import pandas as pd

from recsys.baselines import fit_popularity, popularity_counts


def history():
    return pd.DataFrame({
        "date":     [20220410, 20220410, 20220419, 20220420, 20220421, 20220421],
        "video_id": [0,        0,        1,        2,        2,        3],
        "label":    [1,        1,        1,        1,        1,        0],
    })


def test_counts_only_positives():
    np.testing.assert_array_equal(popularity_counts(history(), n_items=5), [2, 1, 2, 0, 0])


def test_window_counts_last_n_calendar_days():
    np.testing.assert_array_equal(popularity_counts(history(), 5, window_days=1), [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(popularity_counts(history(), 5, window_days=3), [0, 1, 2, 0, 0])


def test_scorer_gives_every_user_the_same_row():
    scores = fit_popularity(history(), n_items=5)(np.array([7, 8, 9]))
    assert scores.shape == (3, 5)
    assert (scores == scores[0]).all()
