"""Score simulated stat lines against the games that actually happened."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from neuralbball.game import STATS, play_matchup
from neuralbball.paths import BACKTESTS, BOX_SCORES, GAME_RESULTS, RAW

SCORED = ("pts", "reb", "ast", "stl", "blk", "tov", "fg3m")
_BOX_COLUMNS = {
    "points": "pts",
    "reboundsTotal": "reb",
    "assists": "ast",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov",
    "threePointersMade": "fg3m",
}


def slate(day: str) -> pl.DataFrame:
    return (
        pl.scan_csv(GAME_RESULTS, infer_schema_length=0)
        .filter(pl.col("gameDateTimeEst").str.starts_with(day) & (pl.col("gameType") == "Regular Season"))
        .select(
            [
                "gameId",
                "gameDateTimeEst",
                "hometeamId",
                "awayteamId",
                "hometeamCity",
                "hometeamName",
                "awayteamCity",
                "awayteamName",
                "homeScore",
                "awayScore",
            ]
        )
        .collect()
    )


def scheduled_slate(day: str) -> pl.DataFrame:
    """Games on the league schedule, including dates that have not been played yet."""
    frames = []
    for path in sorted(RAW.glob("LeagueSchedule*.csv")):
        names = pl.scan_csv(path, infer_schema_length=0).collect_schema().names()
        if "homeTeamCity" not in names and "hometeamCity" not in names:
            continue
        home_id = "homeTeamId" if "homeTeamId" in names else "hometeamId"
        away_id = "awayTeamId" if "awayTeamId" in names else "awayteamId"
        home_city = "homeTeamCity" if "homeTeamCity" in names else "hometeamCity"
        home_name = "homeTeamName" if "homeTeamName" in names else "hometeamName"
        away_city = "awayTeamCity" if "awayTeamCity" in names else "awayteamCity"
        away_name = "awayTeamName" if "awayTeamName" in names else "awayteamName"
        frames.append(
            pl.scan_csv(path, infer_schema_length=0)
            .filter(pl.col("gameDateTimeEst").str.starts_with(day))
            .select(
                [
                    pl.col("gameId"),
                    pl.col("gameDateTimeEst"),
                    pl.col(home_id).alias("hometeamId"),
                    pl.col(away_id).alias("awayteamId"),
                    pl.col(home_city).alias("hometeamCity"),
                    pl.col(home_name).alias("hometeamName"),
                    pl.col(away_city).alias("awayteamCity"),
                    pl.col(away_name).alias("awayteamName"),
                ]
            )
        )
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames).collect().unique(subset=["gameId"], keep="first").sort("gameDateTimeEst")


def actual_lines(day: str) -> dict[str, dict[int, dict[str, float]]]:
    """Official box scores for one day, keyed by game id then player id."""
    columns = ["gameId", "personId", "numMinutes", *_BOX_COLUMNS]
    frame = (
        pl.scan_csv(BOX_SCORES, infer_schema_length=0)
        .filter(pl.col("gameDateTimeEst").str.starts_with(day))
        .select(columns)
        .collect()
    )
    by_game: dict[str, dict[int, dict[str, float]]] = {}
    for row in frame.iter_rows(named=True):
        try:
            person_id = int(float(row["personId"]))
        except (TypeError, ValueError):
            continue
        minutes = row["numMinutes"]
        try:
            played = float(minutes) > 0 if minutes else False
        except ValueError:
            played = False
        if not played:
            continue
        stats = {}
        for source, name in _BOX_COLUMNS.items():
            try:
                stats[name] = float(row[source] or 0)
            except (TypeError, ValueError):
                stats[name] = 0.0
        by_game.setdefault(row["gameId"], {})[person_id] = stats
    return by_game


def _mae(errors: dict[str, list[float]]) -> dict[str, float | None]:
    return {f"mae_{stat}": float(np.mean(values)) if values else None for stat, values in errors.items()}


def score_game(
    game_id: str,
    home_id: int,
    away_id: int,
    before: str,
    actual: dict[int, dict[str, float]],
    n_sims: int,
    seed: int,
    model_dir: Path | None = None,
) -> dict | None:
    played = play_matchup(home_id, away_id, before, n_sims, seed, model_dir)
    if played is None:
        return None
    mean = played["mean"]
    projected = {}
    for index, player in enumerate(played["players"]):
        projected[player.person_id] = {
            "name": player.name,
            "minutes": float(mean[index, 0]),
            **{stat: float(mean[index, STATS.index(stat)]) for stat in SCORED},
        }
    errors = {stat: [] for stat in SCORED}
    people = set(actual) | set(projected)
    for person_id in people:
        truth = actual.get(person_id, {stat: 0.0 for stat in SCORED})
        guess = projected.get(person_id)
        for stat in SCORED:
            predicted = 0.0 if guess is None else guess[stat]
            errors[stat].append(abs(predicted - truth.get(stat, 0.0)))
    summary = _mae(errors)
    summary["players"] = len(people)
    summary["home_points"] = float(played["scores"][:, 0].mean())
    summary["away_points"] = float(played["scores"][:, 1].mean())
    summary["home_win_prob"] = played["home_win_prob"]
    return summary


def score_slate(day: str, n_sims: int = 80, seed: int = 1, model_dir: Path | None = None) -> pl.DataFrame:
    games = slate(day)
    lines = actual_lines(day)
    records = []
    for index, row in enumerate(games.iter_rows(named=True)):
        home_id = int(float(row["hometeamId"]))
        away_id = int(float(row["awayteamId"]))
        label = f"{row['awayteamCity']} at {row['hometeamCity']}"
        print(f"Simulating {label} ({n_sims} games)", flush=True)
        result = score_game(
            row["gameId"],
            home_id,
            away_id,
            day,
            lines.get(row["gameId"], {}),
            n_sims,
            seed + index,
            model_dir,
        )
        if result is None:
            print(f"  skipped {label}; roster was short", flush=True)
            continue
        result.update(
            {
                "game_id": row["gameId"],
                "day": day,
                "matchup": label,
                "actual_home": float(row["homeScore"]) if row["homeScore"] else None,
                "actual_away": float(row["awayScore"]) if row["awayScore"] else None,
            }
        )
        records.append(result)
        print(
            f"  pts MAE {result['mae_pts']:.2f}  reb {result['mae_reb']:.2f}  ast {result['mae_ast']:.2f}"
            f"  score {result['away_points']:.0f}-{result['home_points']:.0f}"
            f" (actual {result['actual_away']:.0f}-{result['actual_home']:.0f})",
            flush=True,
        )
    if not records:
        return pl.DataFrame()
    frame = pl.DataFrame(records)
    BACKTESTS.mkdir(parents=True, exist_ok=True)
    return frame
