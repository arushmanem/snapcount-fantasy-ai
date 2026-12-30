import numpy as np
import pandas as pd
import pytest

from ml.build_dataset import build_position_dataset
from ml.features.base import mean_last_n
from ml.features.pipeline import POS_BUILDERS, FeatureBuilder
from ml.utils.io import FORMATS, FP_COL_BY_FORMAT, POSITIONS

STATS = [
    "attempts", "passing_yards", "passing_tds", "interceptions", "carries", "rushing_yards",
    "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds",
    "receiving_air_yards", "target_share", *FP_COL_BY_FORMAT.values(),
]


def with_future_ruined(df: pd.DataFrame, week: int) -> pd.DataFrame:
    df = df.copy()
    df[STATS] = df[STATS].astype(float)
    df.loc[df["week"] >= week, STATS] = 9999.0
    return df


@pytest.mark.parametrize("position", POSITIONS)
def test_features_ignore_current_and_future_weeks(api, position):
    """Replacing every stat from week t onward must not change week t's features."""
    week, col = 8, "fantasy_points_ppr"
    real = api.df_stats
    ruined = with_future_ruined(real, week)
    a = FeatureBuilder(real, api.DF_SCHED_REG, col)
    b = FeatureBuilder(ruined, api.DF_SCHED_REG, col)

    playing = real[(real["position"] == position) & (real["week"] == week)]
    checked = 0
    for row in playing.itertuples():
        games = real[real["player_id"] == row.player_id]
        if games["week"].min() >= week:
            continue
        ruined_games = ruined[ruined["player_id"] == row.player_id]
        args = (2024, week, position, row.recent_team)
        assert a.build(games, *args) == b.build(ruined_games, *args)
        checked += 1
    assert checked > 20

    # Prove the test can fail: a week later, the ruined week 8 is history.
    late = real[(real["position"] == position) & (real["week"] == week + 1)]
    late = late[late["player_id"].isin(playing["player_id"])].iloc[0]
    args = (2024, week + 1, position, late["recent_team"])
    assert a.build(real[real["player_id"] == late["player_id"]], *args) != b.build(
        ruined[ruined["player_id"] == late["player_id"]], *args
    )


def test_features_do_not_need_the_week_to_have_been_played(api):
    """An upcoming game has no stats yet. Features must match the later rebuild."""
    week, col = 8, "fantasy_points_ppr"
    before = api.df_stats[api.df_stats["week"] < week]
    full = FeatureBuilder(api.df_stats, api.DF_SCHED_REG, col)
    live = FeatureBuilder(before, api.DF_SCHED_REG, col)
    chase = api.df_stats[api.df_stats["player_display_name"] == "Ja'Marr Chase"]
    args = (2024, week, "WR", "CIN")
    assert full.build(chase, *args) == live.build(chase[chase["week"] < week], *args)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("position", POSITIONS)
def test_training_and_serving_features_match(api, position, fmt):
    """Every 2024 training-style row equals what the API builds for that player."""
    builder = FeatureBuilder(api.df_stats, api.DF_SCHED_REG, FP_COL_BY_FORMAT[fmt])
    dataset = build_position_dataset(api.df_stats, builder, position)
    columns = POS_BUILDERS[position][1]
    sample = dataset.sample(60, random_state=0)
    for row in sample.to_dict(orient="records"):
        proj = api.PREDICTOR.project(api.PREDICTOR.player_games(row["player"]), row["week"], fmt)
        assert proj.source == "model"
        assert {c: row[c] for c in columns} == proj.features


def test_missing_column_raises():
    with pytest.raises(KeyError, match="snap_pct"):
        mean_last_n(pd.DataFrame({"targets": [1, 2]}), "snap_pct", 3)


def test_no_feature_is_silently_constant(api):
    """Catches a renamed column turning into all zeros again."""
    builder = FeatureBuilder(api.df_stats, api.DF_SCHED_REG, "fantasy_points_ppr")
    for position in POSITIONS:
        df = build_position_dataset(api.df_stats, builder, position)
        values = df[POS_BUILDERS[position][1]]
        assert np.isfinite(values.to_numpy()).all()
        assert (values.std() > 0).all()


def test_half_ppr_is_midway(api):
    df = api.df_stats
    expected = df["fantasy_points"] + 0.5 * df["receptions"]
    np.testing.assert_allclose(df["fantasy_points_half_ppr"], expected, atol=1e-4)
