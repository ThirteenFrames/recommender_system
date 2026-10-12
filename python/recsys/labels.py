"""The one label definition for the whole project.

positive = liked OR long view. Not "any action arrived": nearly every view has a play-time event.
The Go side (go/internal/events/label.go) implements the same rule over action events;
keep the two in sync.
"""

import pandas as pd

LABEL_COLUMNS = ("is_like", "long_view")


def label(df: pd.DataFrame) -> pd.Series:
    """Return 1 for a positive interaction, 0 otherwise."""
    return ((df["is_like"] == 1) | (df["long_view"] == 1)).astype("int8")
