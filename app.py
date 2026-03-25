from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from predict import predict_match

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FEATURES_PATH = os.path.join(DATA_DIR, "full_features.csv")

DEFAULT_TEAM_STATS = {
    "elo": 1500,
    "form": 7,
    "attack": 1.0,
    "defence": 1.0,
}

FALLBACK_TEAMS = sorted(
    [
        "Arsenal",
        "Aston Villa",
        "Bournemouth",
        "Brentford",
        "Brighton",
        "Burnley",
        "Chelsea",
        "Crystal Palace",
        "Derby County",
        "Everton",
        "Fulham",
        "Ipswich Town",
        "Leeds United",
        "Leicester City",
        "Liverpool",
        "Man City",
        "Man United",
        "Middlesbrough",
        "Millwall",
        "Newcastle",
        "Norwich City",
        "Nottm Forest",
        "Sheffield United",
        "Southampton",
        "Spurs",
        "Stoke City",
        "Sunderland",
        "Swansea City",
        "Watford",
        "West Brom",
        "West Ham",
        "Wolves",
    ]
)


class PredictionRequest(BaseModel):
    home_team: str = Field(default="Home", min_length=1)
    away_team: str = Field(default="Away", min_length=1)
    home_elo: float = 1500
    away_elo: float = 1500
    home_form: int = 9
    away_form: int = 7
    home_attack: float = 1.0
    home_defence: float = 1.0
    away_attack: float = 1.0
    away_defence: float = 1.0
    h2h_home_win_rate: float = 0.5
    is_pl: int = 1


app = FastAPI(
    title="Football Match Predictor",
    version="2.0.0",
    description="FastAPI frontend and API for the hybrid football prediction model.",
)
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


def _read_features_frame() -> pd.DataFrame | None:
    if not os.path.exists(FEATURES_PATH):
        return None
    return pd.read_csv(FEATURES_PATH, parse_dates=["Date"])


def _clean_float(value: Any, default: float) -> float:
    if pd.isna(value):
        return default
    return float(value)


def _clean_int(value: Any, default: int) -> int:
    if pd.isna(value):
        return default
    return int(value)


@lru_cache(maxsize=1)
def get_teams() -> list[str]:
    df = _read_features_frame()
    if df is None:
        return FALLBACK_TEAMS

    teams = sorted(pd.concat([df["HomeTeam"], df["AwayTeam"]]).dropna().unique().tolist())
    return teams or FALLBACK_TEAMS


@lru_cache(maxsize=1)
def get_team_stats() -> dict[str, dict[str, float | int]]:
    df = _read_features_frame()
    if df is None:
        return {}

    stats: dict[str, dict[str, float | int]] = {}
    for _, row in df.sort_values("Date").iterrows():
        for team, prefix in ((row["HomeTeam"], "Home"), (row["AwayTeam"], "Away")):
            stats[str(team)] = {
                "elo": round(_clean_float(row.get(f"{prefix}Elo", 1500), 1500), 0),
                "form": _clean_int(row.get(f"{prefix}Form", 7), 7),
                "attack": round(_clean_float(row.get(f"{prefix}Attack", 1.0), 1.0), 2),
                "defence": round(_clean_float(row.get(f"{prefix}Defence", 1.0), 1.0), 2),
            }

    return stats


@lru_cache(maxsize=1)
def get_dataset_summary() -> dict[str, Any]:
    df = _read_features_frame()
    if df is None:
        return {
            "match_count": 0,
            "team_count": len(FALLBACK_TEAMS),
            "season_count": 0,
            "latest_season": "N/A",
        }

    seasons = (
        sorted(df["Season"].astype(str).dropna().unique().tolist(), key=int)
        if "Season" in df.columns
        else []
    )
    return {
        "match_count": int(len(df)),
        "team_count": len(get_teams()),
        "season_count": len(seasons),
        "latest_season": seasons[-1] if seasons else "N/A",
    }


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "summary": get_dataset_summary(),
        },
    )


@app.get("/api/summary")
async def api_summary() -> dict[str, Any]:
    return get_dataset_summary()


@app.get("/api/teams")
async def api_teams() -> dict[str, list[str]]:
    return {"teams": get_teams()}


@app.get("/api/team-stats/{team_name}")
async def api_team_stats(team_name: str) -> dict[str, float | int]:
    return get_team_stats().get(team_name, DEFAULT_TEAM_STATS)


@app.post("/api/predict")
async def api_predict(payload: PredictionRequest) -> dict[str, Any]:
    if payload.home_team == payload.away_team:
        raise HTTPException(status_code=400, detail="Choose two different teams.")

    try:
        result = predict_match(
            home_team=payload.home_team,
            away_team=payload.away_team,
            home_elo=payload.home_elo,
            away_elo=payload.away_elo,
            home_form=payload.home_form,
            away_form=payload.away_form,
            home_attack=payload.home_attack,
            home_defence=payload.home_defence,
            away_attack=payload.away_attack,
            away_defence=payload.away_defence,
            h2h_home_win_rate=payload.h2h_home_win_rate,
            is_pl=payload.is_pl,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"success": True, "result": result}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
