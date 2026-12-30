"""Score every model on the held-out test season against two simple baselines.

Run from backend/:  python -m ml.evaluate
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.features.pipeline import to_matrix
from ml.models.registry import ModelRegistry
from ml.train import load_split
from ml.utils.io import FORMATS, METRICS_PATH, POSITIONS
from ml.utils.split import TEST_SEASON, TRAIN_MAX_SEASON, VAL_SEASON


def rule_based_projection(df: pd.DataFrame) -> np.ndarray:
    """The hand-written formula /predict used before the network.

    Kept only as a baseline. The API never calls it.
    """
    trend = df["fp_avg_last_3"] - df["fp_avg"]
    bonus = np.select([trend > 1.5, trend < -1.5], [1.0, -0.5], default=0.0)
    return (df["fp_avg"] + bonus + df["is_home"]).to_numpy()


def score(pred: np.ndarray, y: np.ndarray) -> dict:
    err = pred.astype(np.float64) - y
    return {
        "mae": round(float(np.abs(err).mean()), 4),
        "rmse": round(float(np.sqrt((err**2).mean())), 4),
    }


def main() -> None:
    registry = ModelRegistry.load()
    results = []
    for pos in POSITIONS:
        for fmt in FORMATS:
            df = load_split(pos, fmt, "test")
            if set(df["season"]) != {TEST_SEASON}:
                raise ValueError(f"{pos}-{fmt}: test data is not only {TEST_SEASON}")
            y = df["y"].to_numpy()
            loaded = registry.get(pos, fmt)
            results.append(
                {
                    "position": pos,
                    "format": fmt,
                    "rows": len(df),
                    "network": score(loaded.predict(to_matrix(df, loaded.features)), y),
                    "old_rules": score(rule_based_projection(df), y),
                    "season_average": score(df["fp_avg"].to_numpy(), y),
                }
            )

    report = {
        "train_seasons": f"2018-{TRAIN_MAX_SEASON}",
        "validation_season": VAL_SEASON,
        "test_season": TEST_SEASON,
        "rows_scored": "player-weeks with at least one earlier game that season",
        "results": results,
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n")

    names = ("network", "old_rules", "season_average")
    print(f"Test season {TEST_SEASON} (lower is better)\n")
    print(f"{'':<14}{'':>6}  {'---------- MAE ----------':^27}  {'---------- RMSE ---------':^27}")
    head = f"{'network':>9}{'rules':>9}{'average':>9}"
    print(f"{'model':<14}{'rows':>6}  {head}  {head}")
    for r in results:
        cells = ["".join(f"{r[n][m]:>9.3f}" for n in names) for m in ("mae", "rmse")]
        print(f"{r['position'] + ' ' + r['format']:<14}{r['rows']:>6}  {cells[0]}  {cells[1]}")
    print()
    for m in ("mae", "rmse"):
        for base in names[1:]:
            wins = sum(r["network"][m] < r[base][m] for r in results)
            print(f"Network has lower {m.upper()} than {base}: {wins} of {len(results)}")
    print(f"\nSaved {METRICS_PATH}")


if __name__ == "__main__":
    main()
