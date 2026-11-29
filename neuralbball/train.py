"""Fit a position prototype, then a checkpoint for every player."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date

import numpy as np
import polars as pl

from neuralbball.model import ACTIONS, PlayerModel
from neuralbball.paths import MANIFEST, PLAYERS, PLAYER_DIRECTORY, PLAYER_GAMES, POSSESSIONS, PROTOTYPES
from neuralbball.profiles import (
    DECAY,
    N_COUNTS,
    N_IN,
    N_PROFILE,
    add_chance,
    assemble,
    empty_counts,
    prior_from_totals,
    rates,
)

MIN_ACTOR = 40
TRAIN_TYPES = ("Regular Season", "Playoffs")
PROTOTYPE_ROWS = 120_000


def player_positions(path=PLAYER_DIRECTORY) -> dict[int, str]:
    frame = pl.read_csv(
        path,
        columns=["personId", "guard", "forward", "center"],
        schema_overrides={"personId": pl.Utf8, "guard": pl.Utf8, "forward": pl.Utf8, "center": pl.Utf8},
        infer_schema_length=0,
    )
    positions = {}
    for person, guard, forward, center in frame.iter_rows():
        try:
            person_id = int(float(person))
        except (TypeError, ValueError):
            continue
        guard_flag = guard == "1"
        center_flag = center == "1"
        if center_flag and not guard_flag:
            positions[person_id] = "center"
        elif guard_flag:
            positions[person_id] = "guard"
        elif forward == "1":
            positions[person_id] = "forward"
        else:
            positions[person_id] = "forward"
    return positions


def _date_text(value: str | None) -> str:
    return (value or "")[:10]


def load_training_tables(before: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    chances = pl.read_parquet(POSSESSIONS).filter(
        (pl.col("lineup_ok") == 1)
        & pl.col("game_type").is_in(list(TRAIN_TYPES))
        & (pl.col("game_date").str.slice(0, 10) < before)
        & (pl.col("actor_id") > 0)
        & pl.col("action").is_in(list(ACTIONS))
    )
    appearances = pl.read_parquet(PLAYER_GAMES).filter(pl.col("game_date").str.slice(0, 10) < before)
    return chances, appearances


def league_prior(chances: pl.DataFrame) -> np.ndarray:
    """Rates a typical on-court player would have, used to shrink small samples."""
    shots = chances.filter(pl.col("action").is_in(["shot2", "shot3"]))
    shot2 = chances.filter(pl.col("action") == "shot2")
    shot3 = chances.filter(pl.col("action") == "shot3")
    free_throws = chances.filter((pl.col("action") == "freethrow") & (pl.col("ft_att") > 0))
    turnovers = chances.filter(pl.col("action") == "turnover")
    rebounds = chances.filter(pl.col("rebound_id") > 0).height
    stocks = chances.filter((pl.col("steal_id") > 0) | (pl.col("block_id") > 0)).height
    participations = max(chances.height * 10, 1)
    totals = np.array(
        [
            participations,
            chances.height,
            shot2.height,
            shot2.filter(pl.col("result") == "made").height,
            shot3.height,
            shot3.filter(pl.col("result") == "made").height,
            int(free_throws["ft_att"].sum() or 0),
            int(free_throws["ft_made"].sum() or 0),
            turnovers.height,
            rebounds,
            stocks,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    # prior_from_totals treats index 10 and 11 as steals and blocks. Keep their sum.
    totals[10] = stocks
    prior = prior_from_totals(totals)
    if shots.height:
        prior[1] = shot3.height / shots.height
    return prior.astype(np.float32)


def _starter_map(appearances: pl.DataFrame) -> dict[tuple[str, int], int]:
    needed = appearances.select(["game_id", "person_id", "starter"])
    return {
        (game_id, int(person_id)): int(starter)
        for game_id, person_id, starter in needed.iter_rows()
    }


def _grow(array: np.ndarray, cursor: int, extra: int) -> np.ndarray:
    if cursor + extra < array.shape[0]:
        return array
    larger = np.zeros((max(array.shape[0] * 2, cursor + extra + 1),) + array.shape[1:], dtype=array.dtype)
    larger[: array.shape[0]] = array
    return larger


def build_examples(
    chances: pl.DataFrame,
    appearances: pl.DataFrame,
    prior: np.ndarray,
    only: set[int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray]]:
    """One row per on-court player per chance. Profiles use only earlier games."""
    ordered = chances.sort(["game_date", "game_id", "possession_id"])
    starters = _starter_map(appearances)
    columns = {
        name: ordered[name].to_numpy()
        for name in [
            "game_id",
            "game_date",
            "period",
            "clock_sec",
            "margin",
            "offense_id",
            "defense_id",
            "home_id",
            "actor_id",
            "action",
            "result",
            "ft_att",
            "ft_made",
            "rebound_id",
            "steal_id",
            "block_id",
            "assist_id",
            *[f"off_{index}" for index in range(1, 6)],
            *[f"def_{index}" for index in range(1, 6)],
        ]
    }
    count = ordered.height
    # A full build stores every on-court player. An update stores only the players who played.
    capacity = count * (2 if only is not None else 10)
    features = np.zeros((capacity, N_IN), dtype=np.float32)
    player_ids = np.zeros(capacity, dtype=np.int64)
    action = np.full(capacity, -1, dtype=np.int8)
    make = np.full(capacity, np.nan, dtype=np.float32)
    free_throw = np.full(capacity, np.nan, dtype=np.float32)
    usage = np.full(capacity, np.nan, dtype=np.float32)
    rebound = np.full(capacity, np.nan, dtype=np.float32)
    steal = np.full(capacity, np.nan, dtype=np.float32)
    block = np.full(capacity, np.nan, dtype=np.float32)
    assist = np.full(capacity, np.nan, dtype=np.float32)
    counts: dict[int, np.ndarray] = defaultdict(empty_counts)
    action_index = {name: index for index, name in enumerate(ACTIONS)}
    cursor = 0
    game_key = None
    faded: set[int] = set()

    for row in range(count):
        key = columns["game_id"][row]
        if key != game_key:
            game_key = key
            faded = set()
        offense = [int(columns[f"off_{index}"][row]) for index in range(1, 6)]
        defense = [int(columns[f"def_{index}"][row]) for index in range(1, 6)]
        for person in offense + defense:
            if person and person not in faded:
                counts[person] *= DECAY
                faded.add(person)
        snapshot = {person: rates(counts[person], prior) for person in offense + defense if person}
        actor = int(columns["actor_id"][row])
        kind = columns["action"][row]
        made = columns["result"][row] == "made"
        ft_att = int(columns["ft_att"][row] or 0)
        ft_made = int(columns["ft_made"][row] or 0)
        rebound_id = int(columns["rebound_id"][row] or 0)
        steal_id = int(columns["steal_id"][row] or 0)
        block_id = int(columns["block_id"][row] or 0)
        assist_id = int(columns["assist_id"][row] or 0)
        has_rebound = rebound_id > 0
        is_turnover = kind == "turnover"
        is_shot = kind in {"shot2", "shot3"}
        period = float(columns["period"][row]) / 5.0
        clock = min(float(columns["clock_sec"][row]) / 720.0, 1.5)
        margin = float(columns["margin"][row])
        home = int(columns["home_id"][row])
        offense_is_home = int(int(columns["offense_id"][row]) == home)
        when = _date_text(columns["game_date"][row])
        game_id = str(columns["game_id"][row])

        for side, on_offense in ((offense, 1.0), (defense, 0.0)):
            side_rates = [snapshot.get(person, prior) for person in side]
            for slot, person in enumerate(side):
                if not person or (only is not None and person not in only):
                    continue
                others = [side_rates[other] for other in range(5) if other != slot]
                mates = np.mean(others, axis=0) if others else prior
                opponents = np.mean([snapshot.get(other, prior) for other in (defense if on_offense else offense)], axis=0)
                team_margin = margin if on_offense else -margin
                state = np.array(
                    [
                        period,
                        clock,
                        np.clip(team_margin / 20.0, -2.0, 2.0),
                        offense_is_home if on_offense else 1.0 - offense_is_home,
                        on_offense,
                        float(starters.get((game_id, person), 0)),
                    ],
                    dtype=np.float32,
                )
                if cursor >= features.shape[0]:
                    features = _grow(features, cursor, 1)
                    player_ids = _grow(player_ids, cursor, 1)
                    action = _grow(action, cursor, 1)
                    make = _grow(make, cursor, 1)
                    free_throw = _grow(free_throw, cursor, 1)
                    usage = _grow(usage, cursor, 1)
                    rebound = _grow(rebound, cursor, 1)
                    steal = _grow(steal, cursor, 1)
                    block = _grow(block, cursor, 1)
                    assist = _grow(assist, cursor, 1)
                features[cursor] = assemble(state, side_rates[slot], mates, opponents)
                player_ids[cursor] = person
                is_actor = person == actor
                if on_offense:
                    usage[cursor] = 1.0 if is_actor else 0.0
                if is_actor:
                    action[cursor] = action_index[kind]
                    if is_shot:
                        make[cursor] = 1.0 if made else 0.0
                    if kind == "freethrow" and ft_att > 0:
                        free_throw[cursor] = ft_made / ft_att
                if has_rebound:
                    rebound[cursor] = 1.0 if person == rebound_id else 0.0
                if is_turnover and not on_offense:
                    steal[cursor] = 1.0 if person == steal_id else 0.0
                if is_shot and not on_offense:
                    block[cursor] = 1.0 if person == block_id else 0.0
                if is_shot and made and on_offense and not is_actor:
                    assist[cursor] = 1.0 if person == assist_id else 0.0
                cursor += 1

        for person in offense + defense:
            if not person:
                continue
            add_chance(
                counts[person],
                used=person == actor,
                action=kind,
                made=made,
                ft_att=ft_att,
                ft_made=ft_made,
                turnover=is_turnover,
            )
        if row and row % 100000 == 0:
            print(f"  chances {row:,}/{count:,}", flush=True)
        if rebound_id:
            counts[rebound_id][9] += 1.0
        if steal_id:
            counts[steal_id][10] += 1.0
        if block_id:
            counts[block_id][11] += 1.0
        if assist_id:
            counts[assist_id][12] += 1.0
        _ = when

    labels = {
        "action": action[:cursor],
        "make": make[:cursor],
        "ft": free_throw[:cursor],
        "usage": usage[:cursor],
        "reb": rebound[:cursor],
        "stl": steal[:cursor],
        "blk": block[:cursor],
        "ast": assist[:cursor],
    }
    packed = {
        "features": features[:cursor],
        "player_ids": player_ids[:cursor],
        **labels,
    }
    return packed, {person: value.copy() for person, value in counts.items()}


def _labels_of(packed: dict[str, np.ndarray], index: np.ndarray) -> dict[str, np.ndarray]:
    return {name: packed[name][index] for name in ("action", "make", "ft", "usage", "reb", "stl", "blk", "ast")}


def _sample(index: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if index.size <= limit:
        return index
    return rng.choice(index, size=limit, replace=False)


def chances_per_team(before: str) -> float:
    chances = pl.read_parquet(POSSESSIONS).filter(
        (pl.col("game_type").is_in(list(TRAIN_TYPES)))
        & (pl.col("game_date").str.slice(0, 10) < before)
        & (pl.col("offense_id") > 0)
    )
    per_team = chances.group_by(["game_id", "offense_id"]).len()
    if per_team.height == 0:
        return 100.0
    return float(per_team["len"].mean())


def train(
    before: str,
    epochs: int = 4,
    prototype_epochs: int = 6,
    lr: float = 0.004,
    warm: bool = False,
    seed: int = 7,
    only: set[int] | None = None,
    players_dir=PLAYERS,
    write_manifest: bool = True,
) -> None:
    """Train through the day before `before` and write one checkpoint per player."""
    rng = np.random.default_rng(seed)
    chances, appearances = load_training_tables(before)
    if chances.height == 0:
        raise SystemExit(f"No chances before {before}. Build possessions first.")
    prior = league_prior(chances)
    print(f"Building examples from {chances.height:,} chances before {before}", flush=True)
    packed, counts = build_examples(chances, appearances, prior, only)
    print(f"Examples {packed['features'].shape[0]:,}", flush=True)
    positions = player_positions()
    player_ids = packed["player_ids"]
    present = [int(person) for person in np.unique(player_ids) if int(person) > 0]
    if only is not None:
        present = [person for person in present if person in only]

    prototypes: dict[str, PlayerModel] = {}
    if only is not None:
        for position in ("guard", "forward", "center"):
            path = PROTOTYPES / f"{position}.npz"
            prototypes[position] = PlayerModel.load(path)[0] if path.exists() else PlayerModel(rng)
    for position in ("guard", "forward", "center"):
        if only is not None:
            break
        members = [person for person in present if positions.get(person, "forward") == position]
        if not members:
            prototypes[position] = PlayerModel(rng)
            continue
        member_rows = np.isin(player_ids, np.array(members, dtype=np.int64))
        actor_rows = np.flatnonzero(member_rows & (packed["action"] >= 0))
        other_rows = np.flatnonzero(member_rows & (packed["action"] < 0))
        chosen = np.concatenate([_sample(actor_rows, PROTOTYPE_ROWS // 2, rng), _sample(other_rows, PROTOTYPE_ROWS // 2, rng)])
        model = PlayerModel(rng)
        loss = model.fit(packed["features"][chosen], _labels_of(packed, chosen), prototype_epochs, lr, 2048, rng)
        model.save(
            PROTOTYPES / f"{position}.npz",
            position=position,
            counts=np.zeros(N_COUNTS, dtype=np.float64),
            specialized=0,
            trained_through=before,
            n_actor=int(actor_rows.size),
        )
        prototypes[position] = model
        print(f"Prototype {position}  rows {chosen.size:,}  loss {loss:.4f}", flush=True)

    players_dir.mkdir(parents=True, exist_ok=True)
    player_epochs = 2 if warm else epochs
    player_lr = lr / 2 if warm else lr
    specialized = 0
    for index, person in enumerate(present, start=1):
        rows = np.flatnonzero(player_ids == person)
        actor_rows = int(np.sum(packed["action"][rows] >= 0))
        position = positions.get(person, "forward")
        champion = PLAYERS / f"{person}.npz"
        if warm and champion.exists():
            model, _meta = PlayerModel.load(champion)
        else:
            model = PlayerModel(copy_from=prototypes[position])
        do_fit = actor_rows >= MIN_ACTOR or (warm and champion.exists())
        loss = 0.0
        if do_fit and rows.size:
            loss = model.fit(packed["features"][rows], _labels_of(packed, rows), player_epochs, player_lr, 1024, rng)
            specialized += 1
        model.save(
            players_dir / f"{person}.npz",
            person_id=person,
            position=position,
            counts=counts.get(person, empty_counts()),
            specialized=int(do_fit),
            trained_through=before,
            n_actor=actor_rows,
        )
        if index % 100 == 0 or index == len(present):
            print(f"Players {index}/{len(present)}  last loss {loss:.4f}", flush=True)

    pace = chances_per_team(before)
    if not write_manifest:
        print(f"Updated {len(present)} players through {before} without promoting the manifest.", flush=True)
        return
    manifest = {
        "trained_through": before,
        "n_in": N_IN,
        "n_profile": N_PROFILE,
        "prior": [float(value) for value in prior],
        "chances_per_team": pace,
        "players": len(present),
        "specialized": specialized,
        "built_on": date.today().isoformat(),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Saved {len(present)} players ({specialized} specialized) through {before}. "
        f"Chances per team {pace:.1f}",
        flush=True,
    )
