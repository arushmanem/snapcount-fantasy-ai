"""Turns a player, week and scoring format into a projection for the API."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import pandas as pd

from ml.features.pipeline import FeatureBuilder, to_matrix
from ml.models.registry import ModelRegistry
from ml.utils.io import FP_COL_BY_FORMAT, POSITIONS


class PlayerLookupError(ValueError):
    """The name does not identify exactly one player."""


@dataclass
class Projection:
    points: float
    source: str  # "model" or "fallback"
    position: str
    team: str
    opponent: str  # "BYE" when the team has no game
    is_home: bool
    fallback_reason: Optional[str] = None  # "bye_week" or "no_prior_games"
    features: Dict[str, float] = field(default_factory=dict)  # raw model inputs


class Predictor:
    def __init__(self, registry: ModelRegistry, df_stats: pd.DataFrame, df_sched: pd.DataFrame, season: int):
        self.registry = registry
        self.season = season
        self.df_stats = df_stats[
            (df_stats["season"] == season) & df_stats["position"].isin(POSITIONS)
        ]
        self.builders = {
            fmt: FeatureBuilder(df_stats, df_sched, col) for fmt, col in FP_COL_BY_FORMAT.items()
        }

    def player_games(self, name: str) -> pd.DataFrame:
        """All of a player's games this season. Empty if the name is unknown."""
        games = self.df_stats[self.df_stats["player_display_name"] == name]
        if games["player_id"].nunique() > 1:
            raise PlayerLookupError(f"More than one player is named {name}")
        return games.sort_values("week")

    @staticmethod
    def team_for_week(games: pd.DataFrame, week: int) -> str:
        """The player's team that week, which is public before kickoff.

        Uses the team listed for that week, so a player traded midweek gets the
        right opponent. Otherwise the last team before it. No stats are read.
        """
        for rows in (games[games["week"] == week], games[games["week"] < week].tail(1)):
            if not rows.empty:
                return str(rows["recent_team"].iloc[0])
        return str(games["recent_team"].iloc[0])

    def project(self, games: pd.DataFrame, week: int, fmt: str) -> Projection:
        position = str(games["position"].iloc[0])
        team = self.team_for_week(games, week)
        builder = self.builders[fmt]
        game = builder.game(self.season, week, team)

        if game is None:
            return Projection(0.0, "fallback", position, team, "BYE", False, "bye_week")

        loaded = self.registry.get(position, fmt)
        matchup = (position, team, game["opponent"], bool(game["is_home"]))
        if not (games["week"] < week).any():
            # Nothing to build features from. Use the average player at the position
            # in the training data, and say so.
            return Projection(loaded.train_mean_points, "fallback", *matchup, "no_prior_games")

        features = builder.build(games, self.season, week, position, team)
        X = to_matrix(pd.DataFrame([features]), loaded.features)
        return Projection(float(loaded.predict(X)[0]), "model", *matchup, None, features)
