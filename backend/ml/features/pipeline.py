"""Builds the model inputs for one player in one week.

Both ml/build_dataset.py (training) and ml/predict.py (the API) call
FeatureBuilder.build(), so the two cannot compute a feature differently.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ml.features.qb import QB_FEATURES, build_qb_features
from ml.features.rb import RB_FEATURES, build_rb_features
from ml.features.te import TE_FEATURES, build_te_features
from ml.features.wr import WR_FEATURES, build_wr_features

POS_BUILDERS = {
    "QB": (build_qb_features, QB_FEATURES),
    "RB": (build_rb_features, RB_FEATURES),
    "WR": (build_wr_features, WR_FEATURES),
    "TE": (build_te_features, TE_FEATURES),
}

# Weather is blank for indoor games and for some outdoor ones. Reading a blank as
# 0 would mean "0 degrees", so use neutral values instead. The outdoor numbers are
# the 2018-2022 (training seasons) averages.
INDOOR_TEMP_F, INDOOR_WIND_MPH = 70.0, 0.0
OUTDOOR_TEMP_F, OUTDOOR_WIND_MPH = 58.0, 8.0


def extract_weather(game: pd.Series) -> dict:
    roof = str(game["roof"]).lower()
    is_dome = roof in ("dome", "closed")
    is_outdoor = roof in ("outdoors", "open")
    default_temp = INDOOR_TEMP_F if is_dome else OUTDOOR_TEMP_F
    default_wind = INDOOR_WIND_MPH if is_dome else OUTDOOR_WIND_MPH
    return {
        "temp_f": float(game["temp"]) if pd.notna(game["temp"]) else default_temp,
        "wind_mph": float(game["wind"]) if pd.notna(game["wind"]) else default_wind,
        "is_dome": int(is_dome),
        "is_outdoor": int(is_outdoor),
    }


def build_schedule_team_map(df_sched: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: opponent, home/away and weather."""
    rows = []
    for _, g in df_sched.iterrows():
        shared = {"season": int(g["season"]), "week": int(g["week"]), **extract_weather(g)}
        home, away = str(g["home_team"]), str(g["away_team"])
        rows.append({**shared, "team": home, "opponent": away, "is_home": 1})
        rows.append({**shared, "team": away, "opponent": home, "is_home": 0})
    return pd.DataFrame(rows)


class FeatureBuilder:
    """Feature lookups for one scoring format."""

    def __init__(self, df_stats: pd.DataFrame, df_sched: pd.DataFrame, fp_col: str):
        self.fp_col = fp_col
        team_map = build_schedule_team_map(df_sched)
        self._games: Dict[Tuple[int, int, str], dict] = {
            (g["season"], g["week"], g["team"]): g for g in team_map.to_dict(orient="records")
        }
        self._allowed = self._points_allowed(df_stats, team_map)

    def _points_allowed(self, df_stats: pd.DataFrame, team_map: pd.DataFrame) -> dict:
        """(season, position) -> table of weeks x defenses.

        Each cell is the average points scored that week by an opposing player at
        that position.
        """
        merged = df_stats[["season", "week", "position", "recent_team", self.fp_col]].merge(
            team_map[["season", "week", "team", "opponent"]],
            left_on=["season", "week", "recent_team"],
            right_on=["season", "week", "team"],
            how="left",
        )
        if merged["opponent"].isna().any():
            bad = merged.loc[merged["opponent"].isna(), ["season", "recent_team"]].drop_duplicates()
            raise ValueError(f"Stats rows with no scheduled game: {bad.values.tolist()[:10]}")
        return {
            key: g.pivot_table(index="week", columns="opponent", values=self.fp_col, aggfunc="mean")
            for key, g in merged.groupby(["season", "position"])
        }

    def game(self, season: int, week: int, team: str) -> Optional[dict]:
        """The team's game that week, or None on a bye."""
        return self._games.get((int(season), int(week), team))

    def opp_fp_allowed(self, season: int, week: int, defense: str, position: str) -> float:
        """What this defense allowed per game in earlier weeks of the season."""
        table = self._allowed[(int(season), position)]
        prior = table.loc[table.index < week]
        if prior.empty:
            raise ValueError(f"No games before {season} week {week}")
        if defense in prior.columns:
            values = prior[defense].to_numpy()
            values = values[~np.isnan(values)]
            if len(values):
                return float(values.mean())
        return float(prior.mean().mean())  # league average

    def build(
        self, player_games: pd.DataFrame, season: int, week: int, position: str, team: str
    ) -> Dict[str, float]:
        """Features for `week`, using only that season's games before `week`.

        The cutoff is applied here, not by the caller, so passing a full season of
        games is safe.
        """
        history = player_games[
            (player_games["season"] == season) & (player_games["week"] < week)
        ].sort_values("week")
        if history.empty:
            raise ValueError("Cannot build features without an earlier game")
        game = self.game(season, week, team)
        if game is None:
            raise ValueError(f"{team} has no game in {season} week {week}")

        builder, columns = POS_BUILDERS[position]
        features = builder(
            history,
            self.fp_col,
            is_home=game["is_home"],
            temp_f=game["temp_f"],
            wind_mph=game["wind_mph"],
            is_dome=game["is_dome"],
            is_outdoor=game["is_outdoor"],
            opp_fp_allowed_vs_pos=self.opp_fp_allowed(season, week, game["opponent"], position),
        )
        # Indexing (not .get) so a missing feature raises instead of becoming 0.
        return {c: features[c] for c in columns}


def to_matrix(rows: pd.DataFrame, columns: list) -> np.ndarray:
    """Feature matrix in the model's column order. Rejects NaN and infinity."""
    X = rows[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        bad = [c for i, c in enumerate(columns) if not np.isfinite(X[:, i]).all()]
        raise ValueError(f"Non-finite values in features: {bad}")
    return X
