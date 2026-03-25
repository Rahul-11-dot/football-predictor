"""
predict.py
----------
High-level prediction API used by the Flask app and CLI.
Combines XGBoost outcome probabilities with Poisson scoreline probabilities.
"""

import pandas as pd

from features import FEATURE_COLS, HOME_ADV_ELO
from model import PoissonScoreModel, load_outcome_model

_outcome_model = None
_poisson_model = None


def _get_models():
    global _outcome_model, _poisson_model
    if _outcome_model is None:
        _outcome_model = load_outcome_model()
    if _poisson_model is None:
        _poisson_model = PoissonScoreModel.load()
    return _outcome_model, _poisson_model


def _python_float_matrix(df: pd.DataFrame) -> list[list[float]]:
    return [[float(value) for value in row] for row in df.values.tolist()]


def predict_match(
    home_elo: float = 1500,
    away_elo: float = 1500,
    home_form: int = 9,
    away_form: int = 7,
    home_attack: float = 1.0,
    home_defence: float = 1.0,
    away_attack: float = 1.0,
    away_defence: float = 1.0,
    h2h_home_win_rate: float = 0.5,
    is_pl: int = 1,
    home_team: str = "Home",
    away_team: str = "Away",
) -> dict:
    """
    Predict a match and return a comprehensive result dict.
    """
    outcome_model, poisson_model = _get_models()

    features = pd.DataFrame(
        [
            {
                "HomeElo": home_elo,
                "AwayElo": away_elo,
                "EloDiff": (home_elo + HOME_ADV_ELO) - away_elo,
                "HomeForm": home_form,
                "AwayForm": away_form,
                "FormDiff": home_form - away_form,
                "HomeAttack": home_attack,
                "HomeDefence": home_defence,
                "AwayAttack": away_attack,
                "AwayDefence": away_defence,
                "H2H_HomeWinRate": h2h_home_win_rate,
                "IsPL": is_pl,
            }
        ]
    )[FEATURE_COLS]

    xgb_proba = outcome_model.predict_proba(features)[0]
    xgb_probs = {
        "away_win": round(float(xgb_proba[0]), 4),
        "draw": round(float(xgb_proba[1]), 4),
        "home_win": round(float(xgb_proba[2]), 4),
    }

    lambda_home, lambda_away = poisson_model.predict_lambdas(
        home_team,
        away_team,
        home_atk_override=home_attack,
        home_def_override=home_defence,
        away_atk_override=away_attack,
        away_def_override=away_defence,
    )
    poisson_probs = poisson_model.outcome_probs(lambda_home, lambda_away)

    blended = {
        "home_win": round(0.60 * poisson_probs["home_win"] + 0.40 * xgb_probs["home_win"], 4),
        "draw": round(0.60 * poisson_probs["draw"] + 0.40 * xgb_probs["draw"], 4),
        "away_win": round(0.60 * poisson_probs["away_win"] + 0.40 * xgb_probs["away_win"], 4),
    }

    mls_home, mls_away, mls_prob = poisson_model.most_likely_score(lambda_home, lambda_away)
    score_matrix = _python_float_matrix(
        poisson_model.score_matrix(lambda_home, lambda_away, max_goals=6)
    )

    best = max(blended, key=blended.get)
    prediction = {
        "home_win": f"{home_team} win",
        "draw": "Draw",
        "away_win": f"{away_team} win",
    }[best]

    return {
        "home_team": home_team,
        "away_team": away_team,
        "xg_home": round(float(lambda_home), 2),
        "xg_away": round(float(lambda_away), 2),
        "outcome_probs": poisson_probs,
        "xgb_probs": xgb_probs,
        "blended_probs": blended,
        "most_likely_score": {
            "home": int(mls_home),
            "away": int(mls_away),
            "probability": round(float(mls_prob), 4),
        },
        "score_matrix": score_matrix,
        "prediction": prediction,
    }


def predict_from_data_row(row: pd.Series) -> dict:
    """Convenience wrapper to predict from a fully featured DataFrame row."""
    return predict_match(
        home_elo=float(row.get("HomeElo", 1500)),
        away_elo=float(row.get("AwayElo", 1500)),
        home_form=int(row.get("HomeForm", 9)),
        away_form=int(row.get("AwayForm", 7)),
        home_attack=float(row.get("HomeAttack", 1.0)),
        home_defence=float(row.get("HomeDefence", 1.0)),
        away_attack=float(row.get("AwayAttack", 1.0)),
        away_defence=float(row.get("AwayDefence", 1.0)),
        h2h_home_win_rate=float(row.get("H2H_HomeWinRate", 0.5)),
        is_pl=int(row.get("IsPL", 1)),
        home_team=str(row.get("HomeTeam", "Home")),
        away_team=str(row.get("AwayTeam", "Away")),
    )


if __name__ == "__main__":
    result = predict_match(
        home_elo=1650,
        away_elo=1580,
        home_form=10,
        away_form=8,
        home_attack=1.4,
        home_defence=0.9,
        away_attack=1.2,
        away_defence=1.1,
        home_team="Arsenal",
        away_team="Man City",
    )
    print(f"\n{result['home_team']} vs {result['away_team']}")
    print(f"xG:        {result['xg_home']} - {result['xg_away']}")
    print(f"Blended:   {result['blended_probs']}")
    print(f"Scoreline: {result['most_likely_score']}")
    print(f"Prediction: {result['prediction']}")
