from __future__ import annotations

import numpy as np
import pandas as pd


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    """Return a column as floats. A missing column is a bug, so fail loudly."""
    if name not in df.columns:
        raise KeyError(f"Feature column '{name}' is not in the data")
    return df[name].to_numpy(dtype=float)


def mean_last_n(df: pd.DataFrame, col: str, n: int) -> float:
    s = _col(df, col)[-n:]
    return float(s.mean()) if len(s) else 0.0


def mean_all(df: pd.DataFrame, col: str) -> float:
    s = _col(df, col)
    return float(s.mean()) if len(s) else 0.0


def std_all(df: pd.DataFrame, col: str) -> float:
    s = _col(df, col)
    return float(s.std()) if len(s) > 1 else 0.0


def count_games(df: pd.DataFrame) -> int:
    return int(len(df))
