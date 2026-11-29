"""Train before a slate, score it, then let the players who played learn that game."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl

from neuralbball.backtest import score_slate
from neuralbball.paths import BACKTESTS, MANIFEST, PLAYER_GAMES
from neuralbball.train import train


def _day_after(day: str) -> str:
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def _players(day: str) -> set[int]:
    frame = (
        pl.scan_parquet(PLAYER_GAMES)
        .filter(
            (pl.col("game_type") == "Regular Season")
            & (pl.col("minutes") > 0)
            & pl.col("game_date").str.starts_with(day)
        )
        .select("person_id")
        .unique()
        .collect()
    )
    return {int(person) for person in frame["person_id"].to_list()}


def _bump(trained_through: str) -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payload["trained_through"] = trained_through
    MANIFEST.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward test on a list of slate dates.")
    parser.add_argument("--dates", nargs="+", required=True, help="Slate dates in order, YYYY-MM-DD.")
    parser.add_argument("--sims", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    dates = list(args.dates)
    trained_through = None
    if MANIFEST.exists():
        trained_through = json.loads(MANIFEST.read_text(encoding="utf-8")).get("trained_through")
    if trained_through != dates[0]:
        print(f"Training on games before {dates[0]}", flush=True)
        train(before=dates[0], epochs=args.epochs)

    frames = []
    for index, day in enumerate(dates):
        print(f"Scoring {day}", flush=True)
        frame = score_slate(day, n_sims=args.sims, seed=20 + index)
        if frame.height:
            frames.append(frame)
        people = _players(day)
        print(f"Learning {day} for {len(people)} players", flush=True)
        train(before=_day_after(day), epochs=2, warm=True, only=people, write_manifest=False)
        _bump(_day_after(day))

    if not frames:
        print("No games were scored.")
        return
    report = pl.concat(frames, how="diagonal")
    BACKTESTS.mkdir(parents=True, exist_ok=True)
    path = BACKTESTS / "walk_forward.csv"
    report.write_csv(path)
    print(report.select(["day", "matchup", "mae_pts", "mae_reb", "mae_ast", "mae_stl", "mae_blk", "mae_tov", "mae_fg3m"]))
    print(f"Mean points MAE {report['mae_pts'].mean():.2f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
