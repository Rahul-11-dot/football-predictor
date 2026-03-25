"""
data_loader.py
--------------
Downloads Premier League and Championship match data and saves merged CSVs.

The original football-data.co.uk CSV endpoint is blocked from some environments.
To keep recent seasons available, this loader uses the openfootball England repo,
which publishes season text files with completed scores for both competitions.
"""

from __future__ import annotations

from datetime import date, datetime
import os
import re

import pandas as pd
import requests

OPENFOOTBALL_BASE = "https://raw.githubusercontent.com/openfootball/england/master"
LEAGUE_FILES = {
    "PL": "1-premierleague",
    "EFL": "2-championship",
}
START_SEASON_YEAR = 2010

COLUMNS_NEEDED = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "League",
    "Season",
]

DATE_LINE_RE = re.compile(r"^\s*\[?([A-Z][a-z]{2}\s+[A-Z][a-z]{2}/\d{1,2}(?:\s+\d{4})?)\]?\s*$")
MATCH_LINE_V_RE = re.compile(
    r"^\s*(?:(\d{1,2}\.\d{2})\s+)?(.+?)\s+v\s+(.+?)\s+(\d+)-(\d+)(?:\s+.*)?$"
)
MATCH_LINE_SCORE_RE = re.compile(
    r"^\s*(?:(\d{1,2}\.\d{2})\s+)?(.+?)\s+(\d+)-(\d+)(?:\s+.*)?\s{2,}(.+?)\s*$"
)


def _current_season_start_year(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def build_seasons(start_year: int = START_SEASON_YEAR, end_year: int | None = None) -> list[str]:
    """Return season folders such as 2025-26, newest first."""
    end_year = end_year if end_year is not None else _current_season_start_year()
    return [f"{year}-{str(year + 1)[-2:]}" for year in range(end_year, start_year - 1, -1)]


def season_code(season_folder: str) -> str:
    """Convert 2025-26 -> 2526 for compatibility with the existing pipeline."""
    start_year, end_suffix = season_folder.split("-")
    return f"{start_year[-2:]}{end_suffix}"


def _canonical_team_name(name: str) -> str:
    name = re.sub(r"\bAFC\b", "", name)
    name = re.sub(r"\bFC\b", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _parse_openfootball_date(text: str, previous_date: datetime | None, season_start_year: int) -> datetime:
    parts = text.split()
    month_text, day_text = parts[1].split("/")
    month = datetime.strptime(month_text, "%b").month
    day = int(day_text)

    if re.search(r"\d{4}$", text):
        return datetime(int(parts[2]), month, day)

    year = previous_date.year if previous_date is not None else season_start_year
    if previous_date is not None and month < previous_date.month:
        year += 1
    return datetime(year, month, day)


def _fetch_text(url: str) -> str:
    response = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return response.text


def _download_openfootball(season_folder: str, league_name: str) -> pd.DataFrame:
    league_file = LEAGUE_FILES[league_name]
    url = f"{OPENFOOTBALL_BASE}/{season_folder}/{league_file}.txt"
    text = _fetch_text(url)

    season_start_year = int(season_folder[:4])
    compact_season = season_code(season_folder)
    rows: list[dict[str, object]] = []
    current_date: datetime | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        date_match = DATE_LINE_RE.match(line)
        if date_match:
            current_date = _parse_openfootball_date(
                date_match.group(1),
                current_date,
                season_start_year,
            )
            continue

        match_v = MATCH_LINE_V_RE.match(line)
        match_score = MATCH_LINE_SCORE_RE.match(line)
        if current_date is None or (match_v is None and match_score is None):
            continue

        if match_v is not None:
            home_team = _canonical_team_name(match_v.group(2))
            away_team = _canonical_team_name(match_v.group(3))
            home_goals = int(match_v.group(4))
            away_goals = int(match_v.group(5))
        else:
            home_team = _canonical_team_name(match_score.group(2))
            away_team = _canonical_team_name(match_score.group(5))
            home_goals = int(match_score.group(3))
            away_goals = int(match_score.group(4))

        rows.append(
            {
                "Date": current_date.date().isoformat(),
                "HomeTeam": home_team,
                "AwayTeam": away_team,
                "FTHG": home_goals,
                "FTAG": away_goals,
                "League": league_name,
                "Season": compact_season,
            }
        )

    if not rows:
        raise RuntimeError(f"No finished matches found in {url}")

    return pd.DataFrame(rows)


def download_all(seasons: list[str] | None = None, data_dir: str = "data") -> pd.DataFrame:
    """
    Download all requested seasons for both leagues and return a combined frame.
    """
    os.makedirs(data_dir, exist_ok=True)
    seasons = seasons or build_seasons()
    all_frames = []

    for league_name in LEAGUE_FILES:
        print(f"\nDownloading {league_name}...")
        league_frames = []
        for season_folder in seasons:
            try:
                df = _download_openfootball(season_folder, league_name)
                league_frames.append(df)
                print(
                    f"  Downloaded {league_name} {season_code(season_folder)} "
                    f"from openfootball - {len(df)} matches"
                )
            except Exception as exc:
                print(
                    f"  WARNING: Could not download {league_name} {season_code(season_folder)}: {exc}"
                )

        if league_frames:
            league_df = pd.concat(league_frames, ignore_index=True)
            out_path = os.path.join(data_dir, f"{league_name.lower()}_raw.csv")
            league_df.to_csv(out_path, index=False)
            print(f"  Saved {len(league_df)} total matches -> {out_path}")
            all_frames.append(league_df)

    if not all_frames:
        raise RuntimeError("No match data could be downloaded from openfootball.")

    return pd.concat(all_frames, ignore_index=True)


def load_and_clean(full_data: pd.DataFrame) -> pd.DataFrame:
    """
    Select the needed columns, parse dates, drop incomplete rows, and sort.
    """
    available = [column for column in COLUMNS_NEEDED if column in full_data.columns]
    data = full_data[available].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    core = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    data.dropna(subset=core, inplace=True)
    data["FTHG"] = data["FTHG"].astype(int)
    data["FTAG"] = data["FTAG"].astype(int)

    data.sort_values("Date", inplace=True)
    data.reset_index(drop=True, inplace=True)

    print(
        f"\nClean dataset: {len(data)} matches across "
        f"{data['Season'].astype(str).nunique()} seasons"
    )
    return data


if __name__ == "__main__":
    raw = download_all()
    clean = load_and_clean(raw)
    clean.to_csv("data/full_clean.csv", index=False)
    print("Saved -> data/full_clean.csv")
