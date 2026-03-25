"""
model.py
--------
Trains two complementary models:

1. XGBoostClassifier (calibrated)
   Predicts match outcome: 0=Away win, 1=Draw, 2=Home win
   Uses a time-based train/test split to report holdout performance

2. PoissonScoreModel
   Predicts expected goals for each side
   Derives scoreline and outcome probabilities
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURE_COLS

MODEL_DIR = "models"
OUTCOME_MODEL_PATH = os.path.join(MODEL_DIR, "outcome_model.pkl")
TEST_SEASON = "latest"
RANDOM_STATE = 42
HOME_ADVANTAGE = 1.35


def _available_seasons(data: pd.DataFrame) -> list[str]:
    return sorted(data["Season"].astype(str).unique(), key=int)


def _resolve_test_season(data: pd.DataFrame, requested_season: str | None) -> str:
    available = _available_seasons(data)
    if not available:
        raise ValueError("No seasons available to split.")

    if requested_season in (None, "", "latest", "latest_available"):
        return available[-1]

    if requested_season in available:
        return requested_season

    fallback = available[-1]
    print(
        f"Requested test season {requested_season} not found. "
        f"Using latest available season {fallback}."
    )
    return fallback


def time_based_split(
    data: pd.DataFrame,
    test_season: str = TEST_SEASON,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split data chronologically with the latest requested season as holdout."""
    resolved_test_season = _resolve_test_season(data, test_season)
    train = data[data["Season"].astype(str) != resolved_test_season].copy()
    test = data[data["Season"].astype(str) == resolved_test_season].copy()
    print(f"Train: {len(train)} matches | Test ({resolved_test_season}): {len(test)} matches")
    return train, test, resolved_test_season


def _build_outcome_pipeline() -> Pipeline:
    xgb = XGBClassifier(
        n_estimators=650,
        learning_rate=0.025,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.15,
        reg_alpha=0.05,
        reg_lambda=1.2,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", CalibratedClassifierCV(xgb, method="sigmoid", cv=5)),
        ]
    )


def train_outcome_model(data: pd.DataFrame, test_season: str = TEST_SEASON) -> tuple:
    """
    Train the calibrated outcome classifier.

    Holdout metrics are reported on the chosen season, then the saved production
    model is refit on all available rows so recent matches are included.
    Returns (final_pipeline, train_accuracy, test_accuracy, X_test, y_test).
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    train, test, resolved_test_season = time_based_split(data, test_season=test_season)
    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty dataset.")

    X_train = train[FEATURE_COLS].fillna(0)
    y_train = train["Result"]
    X_test = test[FEATURE_COLS].fillna(0)
    y_test = test["Result"]

    evaluation_pipeline = _build_outcome_pipeline()

    print("Training outcome model...")
    evaluation_pipeline.fit(X_train, y_train)

    train_pred = evaluation_pipeline.predict(X_train)
    test_pred = evaluation_pipeline.predict(X_test)
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    print(f"\nTrain accuracy : {train_acc:.4f}")
    print(f"Test accuracy  : {test_acc:.4f}")
    print(f"\nClassification report (holdout season {resolved_test_season}):")
    print(
        classification_report(
            y_test,
            test_pred,
            target_names=["Away win", "Draw", "Home win"],
            zero_division=0,
        )
    )

    X_all = data[FEATURE_COLS].fillna(0)
    y_all = data["Result"]
    final_pipeline = _build_outcome_pipeline()
    final_pipeline.fit(X_all, y_all)

    joblib.dump(final_pipeline, OUTCOME_MODEL_PATH)
    print(f"\nFinal model refit on all available data and saved -> {OUTCOME_MODEL_PATH}")

    return final_pipeline, train_acc, test_acc, X_test, y_test


def load_outcome_model():
    """Load a saved outcome model pipeline."""
    if not os.path.exists(OUTCOME_MODEL_PATH):
        raise FileNotFoundError(f"No model found at {OUTCOME_MODEL_PATH}. Run train.py first.")
    return joblib.load(OUTCOME_MODEL_PATH)


class PoissonScoreModel:
    """Simple Poisson model for scoreline probabilities."""

    def __init__(self):
        self.home_advantage = HOME_ADVANTAGE
        self.league_avg_home = 1.5
        self.league_avg_away = 1.1
        self.team_attack: dict[str, float] = {}
        self.team_defence: dict[str, float] = {}

    def fit(self, data: pd.DataFrame):
        """Compute attack and defence strength indexes per team."""
        league_home_avg = data["FTHG"].mean()
        league_away_avg = data["FTAG"].mean()

        self.league_avg_home = league_home_avg
        self.league_avg_away = league_away_avg

        teams = pd.concat([data["HomeTeam"], data["AwayTeam"]]).unique()
        league_avg = (league_home_avg + league_away_avg) / 2

        for team in teams:
            home_games = data[data["HomeTeam"] == team]
            away_games = data[data["AwayTeam"] == team]

            goals_scored = pd.concat([home_games["FTHG"], away_games["FTAG"]]).mean()
            goals_conceded = pd.concat([home_games["FTAG"], away_games["FTHG"]]).mean()

            self.team_attack[team] = goals_scored / league_avg if league_avg else 1.0
            self.team_defence[team] = goals_conceded / league_avg if league_avg else 1.0

        print(f"Poisson model fitted on {len(teams)} teams.")
        return self

    def predict_lambdas(
        self,
        home_team: str,
        away_team: str,
        home_atk_override: float | None = None,
        home_def_override: float | None = None,
        away_atk_override: float | None = None,
        away_def_override: float | None = None,
    ) -> tuple[float, float]:
        """Return (lambda_home, lambda_away) for the two teams."""
        home_attack = home_atk_override or self.team_attack.get(home_team, 1.0)
        home_defence = home_def_override or self.team_defence.get(home_team, 1.0)
        away_attack = away_atk_override or self.team_attack.get(away_team, 1.0)
        away_defence = away_def_override or self.team_defence.get(away_team, 1.0)

        lambda_home = home_attack * away_defence * self.league_avg_home * self.home_advantage
        lambda_away = away_attack * home_defence * self.league_avg_away

        lambda_home = max(0.3, min(5.0, lambda_home))
        lambda_away = max(0.3, min(5.0, lambda_away))

        return round(lambda_home, 3), round(lambda_away, 3)

    def score_matrix(
        self,
        lambda_home: float,
        lambda_away: float,
        max_goals: int = 6,
    ) -> pd.DataFrame:
        """Return a scoreline probability matrix."""
        from scipy.stats import poisson

        probs = np.outer(
            poisson.pmf(range(max_goals), lambda_home),
            poisson.pmf(range(max_goals), lambda_away),
        )
        return pd.DataFrame(probs, index=range(max_goals), columns=range(max_goals))

    def outcome_probs(self, lambda_home: float, lambda_away: float, max_goals: int = 10) -> dict:
        """Derive home/draw/away probabilities from the score matrix."""
        matrix = self.score_matrix(lambda_home, lambda_away, max_goals)
        home_win = float(np.tril(matrix.values, -1).sum())
        draw = float(np.trace(matrix.values))
        away_win = float(np.triu(matrix.values, 1).sum())
        total = home_win + draw + away_win
        return {
            "home_win": round(home_win / total, 4),
            "draw": round(draw / total, 4),
            "away_win": round(away_win / total, 4),
        }

    def most_likely_score(self, lambda_home: float, lambda_away: float) -> tuple[int, int, float]:
        """Return (home_goals, away_goals, probability) for the top scoreline."""
        matrix = self.score_matrix(lambda_home, lambda_away)
        flat = matrix.values.flatten()
        idx = flat.argmax()
        home_goals, away_goals = divmod(idx, len(matrix.columns))
        return home_goals, away_goals, round(float(matrix.values[home_goals, away_goals]), 4)

    def save(self, path: str | None = None):
        path = path or os.path.join(MODEL_DIR, "poisson_model.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"Poisson model saved -> {path}")

    @staticmethod
    def load(path: str | None = None):
        path = path or os.path.join(MODEL_DIR, "poisson_model.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No Poisson model at {path}. Run train.py first.")
        return joblib.load(path)


if __name__ == "__main__":
    data = pd.read_csv("data/full_features.csv", parse_dates=["Date"])

    train_outcome_model(data)

    poisson_model = PoissonScoreModel()
    poisson_model.fit(data)
    poisson_model.save()

    print("\nDone.")
