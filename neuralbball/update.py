"""Keep training players as new games arrive, and keep the old weights if the update gets worse."""

from __future__ import annotations

import json
import shutil
from datetime import date, timedelta

import polars as pl

from neuralbball.backtest import score_slate
from neuralbball.paths import CANDIDATES, MANIFEST, PLAYERS, PLAYER_GAMES, PREVIOUS
from neuralbball.train import train


def _day_after(day: str) -> str:
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def _played(start: str, end: str) -> set[int]:
    """Players who appeared in a regular-season game on or after start and before end."""
    frame = (
        pl.scan_parquet(PLAYER_GAMES)
        .filter(
            (pl.col("game_type") == "Regular Season")
            & (pl.col("minutes") > 0)
            & (pl.col("game_date").str.slice(0, 10) >= start)
            & (pl.col("game_date").str.slice(0, 10) < end)
        )
        .select("person_id")
        .unique()
        .collect()
    )
    return {int(person) for person in frame["person_id"].to_list()}


def _new_dates(trained_through: str) -> list[str]:
    frame = (
        pl.scan_parquet(PLAYER_GAMES)
        .filter(
            (pl.col("game_type") == "Regular Season")
            & (pl.col("game_date").str.slice(0, 10) >= trained_through)
        )
        .select(pl.col("game_date").str.slice(0, 10).alias("day"))
        .unique()
        .collect()
        .sort("day")
    )
    return frame["day"].to_list()


def _pts_mae(day: str, model_dir) -> float | None:
    frame = score_slate(day, n_sims=40, seed=3, model_dir=model_dir)
    if frame.height == 0 or frame["mae_pts"].drop_nulls().is_empty():
        return None
    return float(frame["mae_pts"].mean())


def _promote(people: set[int]) -> None:
    PREVIOUS.mkdir(parents=True, exist_ok=True)
    for person in people:
        candidate = CANDIDATES / f"{person}.npz"
        if not candidate.exists():
            continue
        current = PLAYERS / f"{person}.npz"
        if current.exists():
            shutil.copy2(current, PREVIOUS / current.name)
        shutil.copy2(candidate, current)


def _bump(trained_through: str) -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payload["trained_through"] = trained_through
    MANIFEST.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def update() -> None:
    """Fit the games since the last training run. Promote them only if a held-out slate agrees."""
    if not MANIFEST.exists():
        raise SystemExit("No models to update. Train a first checkpoint set first.")
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    trained_through = payload["trained_through"]
    dates = _new_dates(trained_through)
    if not dates:
        print(f"No regular-season games on or after {trained_through}.")
        return
    if len(dates) == 1:
        people = _played(dates[0], _day_after(dates[0]))
        print(f"One new slate ({dates[0]}). Training {len(people)} players and keeping the previous checkpoints.", flush=True)
        for person in people:
            current = PLAYERS / f"{person}.npz"
            if current.exists():
                PREVIOUS.mkdir(parents=True, exist_ok=True)
                shutil.copy2(current, PREVIOUS / current.name)
        train(before=_day_after(dates[0]), epochs=2, warm=True, only=people, write_manifest=False)
        _bump(_day_after(dates[0]))
        return

    holdout = dates[-1]
    learned = [day for day in dates if day < holdout]
    people = _played(learned[0], holdout)
    print(f"Updating {len(people)} players on {learned[0]} through {learned[-1]}. Holding out {holdout}.", flush=True)
    if CANDIDATES.exists():
        shutil.rmtree(CANDIDATES)
    train(before=holdout, epochs=2, warm=True, only=people, players_dir=CANDIDATES, write_manifest=False)
    previous = _pts_mae(holdout, PLAYERS)
    candidate = _pts_mae(holdout, CANDIDATES)
    print(f"Holdout points MAE  previous {previous}  candidate {candidate}", flush=True)
    if previous is None or candidate is None or candidate > previous * 1.02:
        print("Keeping the previous checkpoints.", flush=True)
        return
    _promote(people)
    holdout_players = _played(holdout, _day_after(holdout))
    print(f"Promoted. Training the {len(holdout_players)} players who played on {holdout}.", flush=True)
    train(before=_day_after(holdout), epochs=2, warm=True, only=holdout_players, write_manifest=False)
    _bump(_day_after(holdout))
