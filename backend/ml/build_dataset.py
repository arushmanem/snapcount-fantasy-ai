"""Build train/validation/test datasets for every position and scoring format.

Run from backend/:  python -m ml.build_dataset
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ml.features.pipeline import POS_BUILDERS, FeatureBuilder
from ml.utils.io import (
    DATASETS_DIR,
    FORMATS,
    FP_COL_BY_FORMAT,
    POSITIONS,
    SCHEMAS_DIR,
    load_schedule,
    load_weekly,
)
from ml.utils.split import SEASONS, TEST_SEASON, TRAIN_MAX_SEASON, VAL_SEASON, split_by_season


def build_position_dataset(
    df_stats: pd.DataFrame, features: FeatureBuilder, position: str
) -> pd.DataFrame:
    """One row per player-week that has at least one earlier game that season."""
    df_pos = df_stats[df_stats["position"] == position]
    rows = []
    # player_id, not name: two players can share a name. Grouping by season means
    # no history carries over from one season to the next.
    for (season, player_id), games in df_pos.groupby(["season", "player_id"], sort=True):
        games = games.sort_values("week")
        for label in games.iloc[1:].itertuples():
            rows.append(
                {
                    "season": int(season),
                    "week": int(label.week),
                    "player_id": player_id,
                    "player": label.player_display_name,
                    "position": position,
                    "team": label.recent_team,
                    "y": float(getattr(label, features.fp_col)),
                    **features.build(games, season, label.week, position, label.recent_team),
                }
            )
    return pd.DataFrame(rows)


def build_format(fmt: str, df_stats: pd.DataFrame, df_sched: pd.DataFrame) -> list:
    features = FeatureBuilder(df_stats, df_sched, FP_COL_BY_FORMAT[fmt])
    lines = []
    for pos in POSITIONS:
        df = build_position_dataset(df_stats, features, pos)
        with open(SCHEMAS_DIR / f"{pos}_{fmt}_features.json", "w") as f:
            json.dump(POS_BUILDERS[pos][1], f, indent=2)
        splits = dict(
            zip(
                ("train", "val", "test"),
                split_by_season(df, TRAIN_MAX_SEASON, VAL_SEASON, TEST_SEASON),
            )
        )
        for name, part in splits.items():
            if part.empty:
                raise ValueError(f"{pos}-{fmt}: {name} split is empty")
            part.to_parquet(DATASETS_DIR / f"{pos}_{fmt}_{name}.parquet", index=False)
        counts = " ".join(f"{k}={len(v)}" for k, v in splits.items())
        lines.append(f"{pos:<3}{fmt:<9} features={len(POS_BUILDERS[pos][1])} {counts}")
    return lines


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading seasons {SEASONS[0]}-{SEASONS[-1]}...")
    df_stats, df_sched = load_weekly(SEASONS), load_schedule(SEASONS)
    print(f"  {len(df_stats)} player-weeks, {len(df_sched)} games")
    print(f"Split: train<={TRAIN_MAX_SEASON}, val={VAL_SEASON}, test={TEST_SEASON}")

    with ProcessPoolExecutor(max_workers=len(FORMATS)) as pool:
        jobs = [pool.submit(build_format, fmt, df_stats, df_sched) for fmt in FORMATS]
        for job in jobs:
            print("\n".join(job.result()))
    print(f"Saved datasets to {DATASETS_DIR}")


if __name__ == "__main__":
    main()
