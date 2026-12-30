from __future__ import annotations

import pandas as pd

TRAIN_MAX_SEASON = 2022
VAL_SEASON = 2023
TEST_SEASON = 2024
SEASONS = list(range(2018, TEST_SEASON + 1))


def split_by_season(df: pd.DataFrame, train_max_season: int, val_season: int, test_season: int):
    """Split by whole seasons so later games never inform earlier ones."""
    if not train_max_season < val_season < test_season:
        raise ValueError("Seasons must be ordered: train < validation < test")
    train = df[df["season"] <= train_max_season].copy()
    val = df[df["season"] == val_season].copy()
    test = df[df["season"] == test_season].copy()
    return train, val, test
