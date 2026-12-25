"""Turns pandas and numpy values into plain JSON values, for the page and for the agent."""

from __future__ import annotations

import math

import pandas as pd

from ._time import iso_z


def clean(value):
    """
    A missing number becomes null, because NaN is not valid JSON and browsers refuse the whole answer.
    A time becomes "2026-12-25T01:00:00Z". A table becomes a list of rows.
    """
    if isinstance(value, pd.DataFrame):
        return [clean(row) for row in value.to_dict("records")]
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(item) for item in value]
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return iso_z(value)
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
