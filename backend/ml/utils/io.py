"""Shared constants, artifact paths and data loading.

Training, evaluation and the API all load data through this module, so a column
always means the same thing everywhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import nfl_data_py as nfl
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
DATASETS_DIR = ARTIFACTS_DIR / "datasets"
SCHEMAS_DIR = ARTIFACTS_DIR / "schemas"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

POSITIONS = ["QB", "RB", "WR", "TE"]
FP_COL_BY_FORMAT = {
    "ppr": "fantasy_points_ppr",
    "half_ppr": "fantasy_points_half_ppr",
    "standard": "fantasy_points",
}
FORMATS = list(FP_COL_BY_FORMAT)

# nfl_data_py.import_schedules() reads habitatring.com, which now returns 404.
# nflverse publishes the same file next to the weekly stats.
SCHEDULE_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"

# The schedule uses the team code of the day; weekly stats use the current one.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def prepare_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Regular-season rows plus the derived columns the features need."""
    df = df[df["season_type"] == "REG"].copy()
    # Half PPR is exactly halfway between standard and full PPR.
    df["fantasy_points_half_ppr"] = (df["fantasy_points"] + df["fantasy_points_ppr"]) / 2

    # nflverse leaves target_share blank when a player had no targets: a true zero.
    # Any other blank is a data problem and must not be hidden.
    blank = df["target_share"].isna()
    if (df.loc[blank, "targets"] > 0).any():
        raise ValueError("target_share is missing for players who had targets")
    df["target_share"] = df["target_share"].fillna(0.0)
    return df.reset_index(drop=True)


def prepare_schedule(df: pd.DataFrame) -> pd.DataFrame:
    """Regular-season games with team codes that match the weekly stats."""
    df = df[df["game_type"] == "REG"].copy()
    for col in ("home_team", "away_team"):
        df[col] = df[col].replace(TEAM_ALIASES)
    return df.reset_index(drop=True)


def load_weekly(seasons: List[int]) -> pd.DataFrame:
    return prepare_weekly(nfl.import_weekly_data(list(seasons), downcast=False))


def load_schedule(seasons: List[int]) -> pd.DataFrame:
    df = pd.read_csv(SCHEDULE_URL, low_memory=False)
    df = df[df["season"].isin(list(seasons))]
    if df.empty:
        raise ValueError(f"No schedule found for seasons {list(seasons)}")
    return prepare_schedule(df)
