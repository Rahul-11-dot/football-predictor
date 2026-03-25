"""
features.py
-----------
Feature engineering pipeline:
  - Season-aware Elo ratings with carryover, league baselines, and goal-margin updates
  - Rolling form
  - Rolling attack / defence strength
  - Head-to-head record
  - Result labels (0=Away win, 1=Draw, 2=Home win)

All features are computed before each match to avoid leakage.
"""

from __future__ import annotations

import math

import pandas as pd


ELO_START = 1500.0
ELO_K = 24.0
HOME_ADV_ELO = 55.0
SEASON_REVERSION = 0.20
LEAGUE_BASE_ELO = {
    "PL": 1525.0,
    "EFL": 1475.0,
}

FORM_WINDOW = 5
STRENGTH_WINDOW = 10
H2H_WINDOW = 5


def add_result_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Add Result column: 2=Home win, 1=Draw, 0=Away win."""

    def _result(row: pd.Series) -> int:
        if row["FTHG"] > row["FTAG"]:
            return 2
        if row["FTHG"] < row["FTAG"]:
            return 0
        return 1

    data = data.copy()
    data["Result"] = data.apply(_result, axis=1)
    return data


def _expected_score(home_rating: float, away_rating: float) -> float:
    return 1.0 / (1.0 + 10 ** ((away_rating - home_rating) / 400.0))


def _season_team_leagues(data: pd.DataFrame) -> dict[str, dict[str, str]]:
    season_lookup: dict[str, dict[str, str]] = {}
    for season, season_df in data.groupby(data["Season"].astype(str), sort=False):
        team_leagues: dict[str, str] = {}
        for _, row in season_df.iterrows():
            team_leagues[row["HomeTeam"]] = row["League"]
            team_leagues[row["AwayTeam"]] = row["League"]
        season_lookup[season] = team_leagues
    return season_lookup


def _roll_ratings_into_season(
    ratings: dict[str, float],
    season_teams: dict[str, str],
) -> dict[str, float]:
    updated: dict[str, float] = {}
    for team, league in season_teams.items():
        baseline = LEAGUE_BASE_ELO.get(league, ELO_START)
        prior = ratings.get(team, baseline)
        updated[team] = ((1.0 - SEASON_REVERSION) * prior) + (SEASON_REVERSION * baseline)
    return updated


def _goal_margin_multiplier(goal_diff: int, rating_gap: float) -> float:
    return math.log(goal_diff + 1.0) * (2.2 / (2.2 + (abs(rating_gap) * 0.001)))


def add_elo(data: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pre-match Elo for home and away teams.

    Improvements over the basic implementation:
      - carry ratings between seasons with mean reversion
      - use separate league baselines
      - scale updates by goal margin
      - store EloDiff with home advantage included
    """
    data = data.copy()
    season_lookup = _season_team_leagues(data)
    ratings: dict[str, float] = {}

    home_elo_pre: list[float] = []
    away_elo_pre: list[float] = []
    last_season: str | None = None

    for _, row in data.iterrows():
        season = str(row["Season"])
        if season != last_season:
            ratings = _roll_ratings_into_season(ratings, season_lookup[season])
            last_season = season

        home_team = row["HomeTeam"]
        away_team = row["AwayTeam"]

        home_rating = ratings.get(home_team, LEAGUE_BASE_ELO.get(row["League"], ELO_START))
        away_rating = ratings.get(away_team, LEAGUE_BASE_ELO.get(row["League"], ELO_START))

        home_elo_pre.append(round(home_rating, 3))
        away_elo_pre.append(round(away_rating, 3))

        effective_home = home_rating + HOME_ADV_ELO
        expected_home = _expected_score(effective_home, away_rating)
        expected_away = 1.0 - expected_home

        if row["FTHG"] > row["FTAG"]:
            actual_home, actual_away = 1.0, 0.0
        elif row["FTHG"] < row["FTAG"]:
            actual_home, actual_away = 0.0, 1.0
        else:
            actual_home, actual_away = 0.5, 0.5

        goal_diff = abs(int(row["FTHG"]) - int(row["FTAG"]))
        margin_multiplier = _goal_margin_multiplier(max(goal_diff, 1), effective_home - away_rating)
        delta_home = ELO_K * margin_multiplier * (actual_home - expected_home)
        delta_away = ELO_K * margin_multiplier * (actual_away - expected_away)

        ratings[home_team] = home_rating + delta_home
        ratings[away_team] = away_rating + delta_away

    data["HomeElo"] = home_elo_pre
    data["AwayElo"] = away_elo_pre
    data["EloDiff"] = (data["HomeElo"] + HOME_ADV_ELO) - data["AwayElo"]
    return data


def _points_from_goals(goals_for: int, goals_against: int) -> int:
    if goals_for > goals_against:
        return 3
    if goals_for == goals_against:
        return 1
    return 0


def add_rolling_form(data: pd.DataFrame, window: int = FORM_WINDOW) -> pd.DataFrame:
    """Add points won in the last `window` matches for each team."""
    data = data.copy()
    team_points: dict[str, list[int]] = {}
    home_form: list[int] = []
    away_form: list[int] = []

    for _, row in data.iterrows():
        home_team = row["HomeTeam"]
        away_team = row["AwayTeam"]

        team_points.setdefault(home_team, [])
        team_points.setdefault(away_team, [])

        home_form.append(sum(team_points[home_team][-window:]))
        away_form.append(sum(team_points[away_team][-window:]))

        team_points[home_team].append(_points_from_goals(int(row["FTHG"]), int(row["FTAG"])))
        team_points[away_team].append(_points_from_goals(int(row["FTAG"]), int(row["FTHG"])))

    data["HomeForm"] = home_form
    data["AwayForm"] = away_form
    data["FormDiff"] = data["HomeForm"] - data["AwayForm"]
    return data


def add_rolling_strength(data: pd.DataFrame, window: int = STRENGTH_WINDOW) -> pd.DataFrame:
    """Add rolling averages of goals scored and conceded."""
    data = data.copy()
    team_scored: dict[str, list[int]] = {}
    team_conceded: dict[str, list[int]] = {}

    home_attack: list[float] = []
    home_defence: list[float] = []
    away_attack: list[float] = []
    away_defence: list[float] = []

    for _, row in data.iterrows():
        home_team = row["HomeTeam"]
        away_team = row["AwayTeam"]

        team_scored.setdefault(home_team, [])
        team_scored.setdefault(away_team, [])
        team_conceded.setdefault(home_team, [])
        team_conceded.setdefault(away_team, [])

        def _avg(values: list[int]) -> float:
            recent = values[-window:]
            return round(sum(recent) / len(recent), 4) if recent else 1.0

        home_attack.append(_avg(team_scored[home_team]))
        home_defence.append(_avg(team_conceded[home_team]))
        away_attack.append(_avg(team_scored[away_team]))
        away_defence.append(_avg(team_conceded[away_team]))

        team_scored[home_team].append(int(row["FTHG"]))
        team_conceded[home_team].append(int(row["FTAG"]))
        team_scored[away_team].append(int(row["FTAG"]))
        team_conceded[away_team].append(int(row["FTHG"]))

    data["HomeAttack"] = home_attack
    data["HomeDefence"] = home_defence
    data["AwayAttack"] = away_attack
    data["AwayDefence"] = away_defence
    return data


def add_h2h(data: pd.DataFrame, window: int = H2H_WINDOW) -> pd.DataFrame:
    """
    Add a home-team head-to-head win rate over the last `window` meetings.

    The history is stored with home/away context so reversed fixtures are scored
    from the current home side's perspective.
    """
    data = data.copy()
    history: dict[frozenset[str], list[tuple[str, float]]] = {}
    rates: list[float] = []

    for _, row in data.iterrows():
        home_team = row["HomeTeam"]
        away_team = row["AwayTeam"]
        key = frozenset([home_team, away_team])
        pair_history = history.get(key, [])

        perspective_values = []
        for prior_home_team, prior_home_value in pair_history[-window:]:
            if prior_home_team == home_team:
                perspective_values.append(prior_home_value)
            else:
                perspective_values.append(1.0 - prior_home_value)

        rate = round(sum(perspective_values) / len(perspective_values), 4) if perspective_values else 0.5
        rates.append(rate)

        if row["FTHG"] > row["FTAG"]:
            home_value = 1.0
        elif row["FTHG"] < row["FTAG"]:
            home_value = 0.0
        else:
            home_value = 0.5

        history.setdefault(key, []).append((home_team, home_value))

    data["H2H_HomeWinRate"] = rates
    return data


def add_league_encoding(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["IsPL"] = (data["League"] == "PL").astype(int)
    return data


FEATURE_COLS = [
    "HomeElo",
    "AwayElo",
    "EloDiff",
    "HomeForm",
    "AwayForm",
    "FormDiff",
    "HomeAttack",
    "HomeDefence",
    "AwayAttack",
    "AwayDefence",
    "H2H_HomeWinRate",
    "IsPL",
]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering pipeline."""
    print("Adding result labels...")
    data = add_result_labels(data)

    print("Computing Elo ratings...")
    data = add_elo(data)

    print("Computing rolling form...")
    data = add_rolling_form(data)

    print("Computing attack/defence strength...")
    data = add_rolling_strength(data)

    print("Computing head-to-head stats...")
    data = add_h2h(data)

    print("Encoding league...")
    data = add_league_encoding(data)

    print(f"Feature engineering complete. Shape: {data.shape}")
    return data


if __name__ == "__main__":
    df = pd.read_csv("data/full_clean.csv", parse_dates=["Date"])
    df = build_features(df)
    df.to_csv("data/full_features.csv", index=False)
    print("Saved -> data/full_features.csv")
    print(df[FEATURE_COLS + ["Result"]].head())
