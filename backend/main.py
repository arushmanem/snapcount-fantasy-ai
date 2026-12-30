from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import os
from typing import List, Literal, Optional

# Gemini (new SDK)
import google.genai as genai

from dotenv import load_dotenv

from ml.models.registry import ModelRegistry
from ml.predict import PlayerLookupError, Predictor, Projection
from ml.utils.io import FP_COL_BY_FORMAT, load_schedule, load_weekly

load_dotenv()

# ----------------------------
# Config
# ----------------------------
CURRENT_YEAR = int(os.environ.get("NFL_SEASON", "2024"))

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
# Use a model your key can actually see (e.g. models/gemini-2.5-flash)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "models/gemini-2.5-flash")

if not GOOGLE_API_KEY:
    print("GOOGLE_API_KEY not set: /predict will use the built-in summary text.")

client: Optional[genai.Client] = None
if GOOGLE_API_KEY:
    client = genai.Client(api_key=GOOGLE_API_KEY, http_options={"api_version": "v1"})

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Models and data (loaded once, at startup)
# ----------------------------
# Models first: if a file is missing the server stops here with a clear error.
REGISTRY = ModelRegistry.load()

df_stats = load_weekly([CURRENT_YEAR])
DF_SCHED_REG = load_schedule([CURRENT_YEAR])
PREDICTOR = Predictor(REGISTRY, df_stats, DF_SCHED_REG, CURRENT_YEAR)

AVAILABLE_WEEKS: List[int] = sorted(
    [int(w) for w in DF_SCHED_REG["week"].dropna().unique().tolist()]
)
DEFAULT_WEEK: int = max(AVAILABLE_WEEKS) if AVAILABLE_WEEKS else 18

# ----------------------------
# Helpers
# ----------------------------
COL_MAP = FP_COL_BY_FORMAT


def get_player_data(name: str) -> pd.DataFrame:
    if df_stats.empty:
        return pd.DataFrame()
    return df_stats[df_stats["player_display_name"] == name].copy()


def clamp_week(week: int) -> int:
    if not AVAILABLE_WEEKS:
        return max(1, week)
    if week < AVAILABLE_WEEKS[0]:
        return AVAILABLE_WEEKS[0]
    if week > AVAILABLE_WEEKS[-1]:
        return AVAILABLE_WEEKS[-1]
    return week


def build_reasons(proj: Projection, games_played: int) -> List[str]:
    """Plain-language list of what went into the number.

    These are the main inputs the network received. They are not weights: the
    network does not report how much each one mattered.
    """
    if proj.fallback_reason == "bye_week":
        return ["On BYE this week."]
    if proj.fallback_reason == "no_prior_games":
        return [
            f"No games before this week, so the model could not run. "
            f"Showing the average {proj.position} score from past seasons instead."
        ]

    f = proj.features
    recent_n = min(3, games_played)
    reasons = [
        f"Season average: {f['fp_avg']:.1f} points over {games_played} game(s).",
        f"Last {recent_n} game(s): {f['fp_avg_last_3']:.1f} points per game.",
    ]
    if proj.position == "QB":
        reasons.append(
            f"Recent passing: {f['pass_yards_avg_last_3']:.0f} yards, "
            f"{f['pass_tds_avg_last_3']:.1f} TDs per game."
        )
    elif proj.position == "RB":
        reasons.append(
            f"Recent workload: {f['rush_att_avg_last_3']:.1f} carries, "
            f"{f['targets_avg_last_3']:.1f} targets per game."
        )
    else:
        reasons.append(
            f"Recent usage: {f['targets_avg_last_3']:.1f} targets per game, "
            f"{f['target_share_avg_last_3']:.0%} of team targets."
        )
    reasons.append(
        f"{proj.opponent} has allowed {f['opp_fp_allowed_vs_pos']:.1f} points "
        f"per opposing {proj.position} this season."
    )
    venue = "Home" if proj.is_home else "Away"
    if f["is_dome"]:
        reasons.append(f"{venue} game, indoors.")
    else:
        reasons.append(f"{venue} game, {f['temp_f']:.0f}°F, {f['wind_mph']:.0f} mph wind.")
    return reasons


def _player_block(label: str, p: dict, scoring: str) -> str:
    if p["source"] == "model":
        origin = "neural network"
    elif p["fallback_reason"] == "bye_week":
        origin = "0 because the team is on BYE"
    else:
        origin = "position average, NOT a prediction for this player"
    inputs = "\n".join(f"  - {r}" for r in p["reasons"])
    return (
        f"{label}: {p['name']} ({p['position']}, {p['team']})\n"
        f"- Projected {scoring.upper()} points: {p['projected_points']} (source: {origin})\n"
        f"- Opponent: {p['opponent']}\n"
        f"- Inputs:\n{inputs}"
    )


def build_prompt(winner: dict, loser: dict, scoring: str, matchup_week: int, cutoff_week: int) -> str:
    """
    matchup_week = the week you're deciding for (opponent/BYE)
    cutoff_week  = the last week of data you're allowed to use (matchup_week - 1)
    """
    margin = abs(winner["projected_points"] - loser["projected_points"])
    return f"""You explain fantasy football start/sit decisions.
The projections below are final. A neural network made them from each player's stats through Week {cutoff_week}, the opponent's defense, and the game's location and weather.

Week {matchup_week}, {scoring.upper()} scoring. Projected margin: {margin:.2f} points.

{_player_block("START", winner, scoring)}

{_player_block("SIT", loser, scoring)}

Write 3 to 5 sentences explaining the recommendation to start {winner['name']}.
Rules:
- Do not change, re-estimate or invent any number. Use only the numbers above.
- The inputs are what the network saw. Do not claim that one input caused the projection.
- If a player is on BYE, say they cannot be started. If a projection is a position average, say so.
- Match your confidence to the margin. Under 2 points is a close call; do not call it one-sided unless it is 4 or more.
"""


def generate_ai_analysis(winner: dict, loser: dict, scoring: str, matchup_week: int, cutoff_week: int) -> str:
    """Text only. The projections are already final and are never read back from here."""
    if winner["fallback_reason"] and winner["fallback_reason"] == loser["fallback_reason"]:
        why = (
            "are on BYE"
            if winner["fallback_reason"] == "bye_week"
            else "have no earlier games this season, so the model cannot project them"
        )
        return f"No recommendation for Week {matchup_week}: both players {why}."

    fallback = (
        f"Start {winner['name']} in Week {matchup_week}. "
        f"They project {winner['projected_points']:.1f} vs {loser['projected_points']:.1f} for {loser['name']} "
        f"({scoring.upper()})."
    )
    for p in (winner, loser):
        if p["fallback_reason"] == "bye_week":
            fallback += f" {p['name']} is on BYE."
        elif p["fallback_reason"] == "no_prior_games":
            fallback += f" {p['name']} has no earlier games, so that number is a position average."

    if client is None:
        return fallback

    prompt = build_prompt(winner, loser, scoring, matchup_week, cutoff_week)

    try:
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        return text if text else fallback
    except Exception as e:
        print(f"AI Error: {e}")
        return fallback


def get_radar_data(
    p1_name: str,
    p2_name: str,
    position: str,
    matchup_week: int | None,
    format: str,
    ) -> List[dict]:
    """
    Radar percentiles computed using data through (matchup_week - 1).
    """
    categories = {
        "QB": ["passing_yards", "passing_tds", "interceptions", "rushing_yards", "rushing_tds"],
        "RB": ["rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards"],
        "WR": ["targets", "receptions", "receiving_yards", "receiving_tds", "rushing_yards"],
        "TE": ["targets", "receptions", "receiving_yards", "receiving_tds", "fantasy_points_scoring"],
    }

    feats = categories.get(position, ["fantasy_points_scoring"])
    target_col = COL_MAP.get(format, "fantasy_points_ppr")

    df_pos = df_stats[df_stats["position"] == position].copy()
    if df_pos.empty:
        return [{"subject": f, "A": 0, "B": 0, "fullMark": 100} for f in feats]

    # ✅ Use cutoff = matchup_week - 1 for radar
    if matchup_week is not None:
        wk = clamp_week(int(matchup_week))
        cutoff = max(0, wk - 1)
        if cutoff > 0:
            df_pos = df_pos[df_pos["week"] <= cutoff]
        else:
            df_pos = df_pos.iloc[0:0]

    if df_pos.empty:
        return [{"subject": f, "A": 0, "B": 0, "fullMark": 100} for f in feats]

    df_pos["fantasy_points_scoring"] = df_pos[target_col]
    agg = df_pos.groupby("player_display_name")[feats].sum(numeric_only=True)

    def pct(player: str, feat: str) -> int:
        if feat not in agg.columns or player not in agg.index:
            return 0
        series = agg[feat]
        if series.nunique(dropna=True) <= 1:
            return 50
        rank = series.rank(pct=True).get(player, 0.0)
        return int(round(rank * 100))

    radar = []
    for f in feats:
        label = f.replace("_", " ").title()
        if f == "fantasy_points_scoring":
            label = f"Fantasy Points ({format.upper()})"
        radar.append({
            "subject": label,
            "A": pct(p1_name, f),
            "B": pct(p2_name, f),
            "fullMark": 100
        })

    return radar


# ----------------------------
# Endpoints
# ----------------------------
@app.get("/")
def health_check():
    return {"status": "ok", "season": CURRENT_YEAR}


@app.get("/weeks")
def get_weeks():
    return {"weeks": AVAILABLE_WEEKS, "default_week": DEFAULT_WEEK}


@app.get("/players/{position}")
def get_players(position: str):
    df_pos = df_stats[df_stats["position"] == position]
    players = df_pos["player_display_name"].dropna().unique().tolist()
    return {"players": sorted(players)}


@app.get("/compare")
def compare_players(player1: str, player2: str, format: str = "ppr", week: int | None = None):
    """
    Returns:
      - history filtered to data through (week - 1) if week is provided
      - radar computed through (week - 1) if week is provided
    """
    df1 = get_player_data(player1)
    df2 = get_player_data(player2)
    if df1.empty and df2.empty:
        return {}

    target_col = COL_MAP.get(format, "fantasy_points_ppr")

    df_combined = pd.concat([df1, df2], ignore_index=True)
    df_combined["player_name"] = df_combined["player_display_name"]
    df_combined["fantasy_points_ppr"] = df_combined[target_col]

    cols = ["week", "player_name", "fantasy_points_ppr"]
    history_df = df_combined[cols].sort_values(by="week")

    # ✅ Trend history uses cutoff = week - 1 (pre-game view)
    if week is not None:
        wk = clamp_week(int(week))
        cutoff = max(0, wk - 1)
        if cutoff > 0:
            history_df = history_df[history_df["week"] <= cutoff]
        else:
            history_df = history_df.iloc[0:0]

    history = history_df.to_dict(orient="records")

    pos = "QB"
    if not df1.empty:
        pos = str(df1["position"].iloc[0])
    elif not df2.empty:
        pos = str(df2["position"].iloc[0])

    radar = get_radar_data(player1, player2, pos, week, format)

    return {"history": history, "radar": radar}


@app.get("/predict")
def predict_winner(
    player1: str,
    player2: str,
    format: Literal["ppr", "half_ppr", "standard"] = "ppr",
    week: int = DEFAULT_WEEK,
):
    """
    Start/Sit for matchup week = week, projected by the trained network.
    Uses stats only through cutoff = (week - 1).
    """
    target_col = COL_MAP[format]
    matchup_week = clamp_week(int(week))
    cutoff = max(0, matchup_week - 1)

    def analyze(name: str) -> Optional[dict]:
        try:
            games = PREDICTOR.player_games(name)
        except PlayerLookupError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if games.empty:
            return None

        # Season-to-date numbers for display, using the same cutoff as the model.
        points = games.loc[games["week"] <= cutoff, target_col]
        games_played = len(points)
        recent_n = min(3, games_played)

        proj = PREDICTOR.project(games, matchup_week, format)
        return {
            "name": name,
            "avg_points": round(float(points.mean()), 2) if games_played else 0.0,
            "recent_avg": round(float(points.tail(3).mean()), 2) if games_played else 0.0,
            "recent_n": recent_n,
            "games_played": games_played,

            "opponent": proj.opponent,
            "is_home": proj.is_home,
            "week": matchup_week,
            "projected_points": round(proj.points, 2),
            "source": proj.source,
            "fallback_reason": proj.fallback_reason,
            "reasons": build_reasons(proj, games_played),
            "position": proj.position,
            "team": proj.team,
        }

    p1 = analyze(player1)
    p2 = analyze(player2)

    if not p1 or not p2:
        raise HTTPException(status_code=404, detail="Player not found")

    # BYE handling: if one is BYE and the other isn't, the non-BYE wins
    if p1["opponent"] == "BYE" and p2["opponent"] != "BYE":
        winner, loser = p2, p1
    elif p2["opponent"] == "BYE" and p1["opponent"] != "BYE":
        winner, loser = p1, p2
    else:
        winner, loser = (p1, p2) if p1["projected_points"] >= p2["projected_points"] else (p2, p1)

    margin = round(abs(p1["projected_points"] - p2["projected_points"]), 2)
    summary = generate_ai_analysis(winner, loser, format, matchup_week, cutoff)

    return {
        "winner": winner["name"],
        "margin": margin,
        "summary": summary,
        "details": [p1, p2],
        # "model" only when the network produced both numbers.
        "source": "model" if p1["source"] == p2["source"] == "model" else "fallback",
        "week": matchup_week,
        "format": format,
        # Optional but useful for debugging/UI text
        "cutoff_week": cutoff,
    }
