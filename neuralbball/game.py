"""Roll a game by asking each on-court player model what it does."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from neuralbball.model import ACTIONS, PlayerModel
from neuralbball.paths import MANIFEST, PLAYERS, PLAYER_DIRECTORY, PLAYER_GAMES, PROTOTYPES
from neuralbball.profiles import N_PROFILE, assemble, empty_counts, outcome_rates, rates
from neuralbball.train import player_positions

STATS = (
    "minutes",
    "pts",
    "reb",
    "oreb",
    "dreb",
    "ast",
    "stl",
    "blk",
    "tov",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "pf",
)
STAT = {name: index for index, name in enumerate(STATS)}
SECONDS_PER_CHANCE = 14.0
# Per-chance steal, block, and assist rates divided into these land an average lineup
# near 7 steals, 5 blocks, and assisted makes on about 60% of field goals.
STEAL_SCALE = 0.075
BLOCK_SCALE = 0.22
ASSIST_SCALE = 0.14
OREB_SHARE = 0.26


def manifest() -> dict:
    if not MANIFEST.exists():
        raise FileNotFoundError("No trained models yet. Run scripts/train_players.py first.")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _prior() -> np.ndarray:
    return np.array(manifest()["prior"], dtype=np.float32)


def chances_per_team() -> int:
    return max(int(round(float(manifest().get("chances_per_team", 100)))), 60)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-8, None)


def _sample(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cumulative = np.cumsum(probs, axis=1)
    draw = rng.random(probs.shape[0])[:, None]
    index = (draw > cumulative).sum(axis=1)
    return np.clip(index, 0, probs.shape[1] - 1)


class _Player:
    def __init__(self, person_id: int, name: str, team_slot: int, model: PlayerModel, profile: np.ndarray, rates_row: dict, minutes: float, starter: bool):
        self.person_id = person_id
        self.name = name
        self.team_slot = team_slot
        self.model = model
        self.profile = profile.astype(np.float32)
        self.rates = rates_row
        self.minutes = minutes
        self.starter = starter


def _load_model(person_id: int, position: str, prior: np.ndarray, model_dir: Path) -> tuple[PlayerModel, np.ndarray, np.ndarray]:
    candidates = [model_dir / f"{person_id}.npz", PLAYERS / f"{person_id}.npz", PROTOTYPES / f"{position}.npz"]
    for path in candidates:
        if path.exists():
            model, meta = PlayerModel.load(path)
            counts = meta.get("counts", empty_counts())
            if not isinstance(counts, np.ndarray) or counts.shape != (13,):
                counts = empty_counts()
            counts = counts.astype(np.float64)
            return model, rates(counts, prior), counts
    model = PlayerModel(np.random.default_rng(person_id % 10_000))
    return model, prior.copy(), empty_counts()


def _names() -> dict[int, str]:
    frame = pl.read_csv(
        PLAYER_DIRECTORY,
        columns=["personId", "firstName", "lastName"],
        schema_overrides={"personId": pl.Utf8, "firstName": pl.Utf8, "lastName": pl.Utf8},
        infer_schema_length=0,
    )
    names = {}
    for person, first, last in frame.iter_rows():
        try:
            names[int(float(person))] = f"{first} {last}".strip()
        except (TypeError, ValueError):
            continue
    return names


def project_roster(
    team_id: int,
    before: str,
    team_slot: int,
    model_dir: Path,
    names: dict[int, str],
    positions: dict[int, str],
    prior: np.ndarray,
    unavailable: set[int] | None = None,
) -> list[_Player]:
    """Minutes and role from the team's recent regular-season games, before tip."""
    logs = (
        pl.scan_parquet(PLAYER_GAMES)
        .filter(
            (pl.col("team_id") == team_id)
            & (pl.col("game_type") == "Regular Season")
            & (pl.col("game_date").str.slice(0, 10) < before)
            & (pl.col("minutes") > 0)
        )
        .select(["game_id", "game_date", "person_id", "minutes", "starter"])
        .collect()
    )
    if logs.height == 0:
        return []
    recent_dates = logs.select(pl.col("game_date").str.slice(0, 10).alias("day")).unique().sort("day", descending=True).head(8)
    recent = logs.with_columns(pl.col("game_date").str.slice(0, 10).alias("day")).join(recent_dates, on="day", how="inner")
    n_games = max(recent_dates.height, 1)
    summary = (
        recent.group_by("person_id")
        .agg(
            (pl.col("minutes").sum() / n_games).alias("minutes"),
            (pl.col("starter").sum() / n_games).alias("starts"),
            pl.len().alias("games"),
        )
        .sort(["minutes", "starts"], descending=True)
    )
    if unavailable:
        summary = summary.filter(~pl.col("person_id").is_in(list(unavailable)))
    kept = summary.filter(pl.col("minutes") >= 3).head(12)
    if kept.height < 5:
        kept = summary.head(5)
    roster = []
    for person_id, minutes, starts, _games in kept.iter_rows():
        person_id = int(person_id)
        position = positions.get(person_id, "forward")
        model, profile, counts = _load_model(person_id, position, prior, model_dir)
        roster.append(
            _Player(
                person_id,
                names.get(person_id, str(person_id)),
                team_slot,
                model,
                profile,
                outcome_rates(counts, prior),
                float(minutes),
                False,
            )
        )
    starter_order = sorted(range(len(roster)), key=lambda index: (kept["starts"][index], kept["minutes"][index]), reverse=True)
    for index in starter_order[:5]:
        roster[index].starter = True
    return roster


def _rotation(roster: list[_Player], n_slots: int) -> np.ndarray:
    """Fill five spots so playing time matches each player's share of the last few games."""
    target = np.array([max(player.minutes, 0.0) for player in roster], dtype=np.float64)
    if target.sum() <= 0:
        target[:] = 1.0
    target *= (5.0 * n_slots) / target.sum()
    used = np.zeros(len(roster), dtype=np.float64)
    slots = np.zeros((n_slots, 5), dtype=np.int64)
    for slot in range(n_slots):
        remaining = target - used
        current = np.argsort(-remaining)[:5]
        used[current] += 1.0
        slots[slot] = current
    return slots


def _predict_lineup(
    roster: list[_Player],
    lineup: np.ndarray,
    opponents: np.ndarray,
    opp_roster: list[_Player],
    period: float,
    clock: float,
    margin: np.ndarray,
    is_home: float,
    on_offense: float,
) -> dict[str, np.ndarray]:
    n_sims = margin.shape[0]
    own = np.stack([roster[int(index)].profile for index in lineup])
    opp = np.stack([opp_roster[int(index)].profile for index in opponents])
    opp_mean = opp.mean(axis=0)
    out = {
        "usage_logit": np.zeros((n_sims, 5), dtype=np.float32),
        "action": np.zeros((n_sims, 5, 4), dtype=np.float32),
        "make": np.zeros((n_sims, 5), dtype=np.float32),
        "ft": np.zeros((n_sims, 5), dtype=np.float32),
        "reb": np.zeros((n_sims, 5), dtype=np.float32),
        "stl": np.zeros((n_sims, 5), dtype=np.float32),
        "blk": np.zeros((n_sims, 5), dtype=np.float32),
        "ast": np.zeros((n_sims, 5), dtype=np.float32),
    }
    state = np.zeros((n_sims, 6), dtype=np.float32)
    state[:, 0] = period
    state[:, 1] = clock
    state[:, 2] = margin
    state[:, 3] = is_home
    state[:, 4] = on_offense
    for slot, index in enumerate(lineup):
        mates = np.delete(own, slot, axis=0).mean(axis=0)
        state[:, 5] = 1.0 if roster[int(index)].starter else 0.0
        features = assemble(state, np.broadcast_to(own[slot], (n_sims, N_PROFILE)), np.broadcast_to(mates, (n_sims, N_PROFILE)), np.broadcast_to(opp_mean, (n_sims, N_PROFILE)))
        pred = roster[int(index)].model.forward(features)
        out["usage_logit"][:, slot] = pred["usage_logit"].reshape(-1)
        out["action"][:, slot] = pred["action"]
        for name in ("make", "ft", "reb", "stl", "blk", "ast"):
            out[name][:, slot] = pred[name]
    return out


def simulate(home: list[_Player], away: list[_Player], n_sims: int, rng: np.random.Generator, n_slots: int | None = None) -> dict:
    """Play `n_sims` games with a shared rotation and independent chance outcomes.

    Each chance uses the player's own usage, shot mix, and shooting percentages from the
    counts stored on the checkpoint. The network heads are not used: after a warm update
    they drift off those counts and were scoring stars in single digits.
    """
    slots = n_slots or chances_per_team()
    home_rot = _rotation(home, slots)
    away_rot = _rotation(away, slots)
    rosters = (home, away)
    rotations = (home_rot, away_rot)
    n_players = len(home) + len(away)
    offset = (0, len(home))
    box = np.zeros((n_sims, n_players, len(STATS)), dtype=np.float32)
    score = np.zeros((n_sims, 2), dtype=np.int16)
    offense = 0
    period = 1
    clock = 720.0
    home_slot = 0
    away_slot = 0
    # Regulation length is fixed so every simulation plays the same number of chances.
    for _step in range(slots * 2 + 2):
        if home_slot >= slots and away_slot >= slots:
            break
        if (offense == 0 and home_slot >= slots) or (offense == 1 and away_slot >= slots):
            offense = 1 - offense
            continue
        slot_index = home_slot if offense == 0 else away_slot
        defense_slot = away_slot if offense == 0 else home_slot
        lineup = rotations[offense][slot_index]
        defenders = rotations[1 - offense][min(defense_slot, slots - 1)]
        off_players = [rosters[offense][int(index)] for index in lineup]
        def_players = [rosters[1 - offense][int(index)] for index in defenders]
        usage = np.array([player.rates["usage"] for player in off_players], dtype=np.float64)
        usage = usage / np.clip(usage.sum(), 1e-8, None)
        actor_slot = rng.choice(5, size=n_sims, p=usage)
        mix = np.stack([player.rates["mix"] for player in off_players])
        action = _sample(mix[actor_slot], rng)
        rows = np.arange(n_sims)
        fg2 = np.array([player.rates["fg2"] for player in off_players])
        fg3 = np.array([player.rates["fg3"] for player in off_players])
        ft_pct = np.array([player.rates["ft_pct"] for player in off_players])
        make_p = np.where(action == ACTIONS.index("shot3"), fg3[actor_slot], fg2[actor_slot])
        made = rng.random(n_sims) < make_p
        actor_index = offset[offense] + lineup[actor_slot]

        shot2 = action == ACTIONS.index("shot2")
        shot3 = action == ACTIONS.index("shot3")
        turnover = action == ACTIONS.index("turnover")
        free_throw = action == ACTIONS.index("freethrow")
        field_goal = shot2 | shot3
        made_fg = field_goal & made
        missed_fg = field_goal & ~made

        box[rows, actor_index, STAT["fga"]] += field_goal
        box[rows, actor_index, STAT["fgm"]] += made_fg
        box[rows, actor_index, STAT["fg3a"]] += shot3
        box[rows, actor_index, STAT["fg3m"]] += shot3 & made
        points = shot2.astype(np.int16) * 2 + shot3.astype(np.int16) * 3
        points = points * made_fg.astype(np.int16)
        box[rows, actor_index, STAT["pts"]] += points
        score[:, offense] += points

        if np.any(made_fg):
            ast_w = np.broadcast_to(np.array([player.rates["ast"] for player in off_players], dtype=np.float64), (n_sims, 5)).copy()
            ast_w[rows, actor_slot] = 0.0
            assisted = made_fg & (rng.random(n_sims) < np.clip(ast_w.sum(axis=1) / ASSIST_SCALE, 0.15, 0.7))
            ast_probs = ast_w / np.clip(ast_w.sum(axis=1, keepdims=True), 1e-6, None)
            passer_slot = _sample(ast_probs, rng)
            passer_index = offset[offense] + lineup[passer_slot]
            credit = rows[assisted]
            box[credit, passer_index[assisted], STAT["ast"]] += 1.0

        if np.any(missed_fg):
            blk_w = np.array([player.rates["blk"] for player in def_players], dtype=np.float64)
            blocked = missed_fg & (rng.random(n_sims) < np.clip(float(blk_w.sum()) / BLOCK_SCALE, 0.02, 0.18))
            blocker_slot = rng.choice(5, size=n_sims, p=blk_w / blk_w.sum())
            blocker_index = offset[1 - offense] + defenders[blocker_slot]
            credit = rows[blocked]
            box[credit, blocker_index[blocked], STAT["blk"]] += 1.0
            off_w = np.array([player.rates["reb"] for player in off_players], dtype=np.float64)
            def_w = np.array([player.rates["reb"] for player in def_players], dtype=np.float64)
            off_slot = rng.choice(5, size=n_sims, p=off_w / off_w.sum())
            def_slot = rng.choice(5, size=n_sims, p=def_w / def_w.sum())
            offensive_board = rng.random(n_sims) < OREB_SHARE
            local_slot = np.where(offensive_board, off_slot, def_slot)
            board_lineup = np.where(offensive_board[:, None], lineup, defenders)
            rebound_index = np.where(offensive_board, offset[offense], offset[1 - offense]) + board_lineup[np.arange(n_sims), local_slot]
            credit = rows[missed_fg]
            box[credit, rebound_index[missed_fg], STAT["reb"]] += 1.0
            box[credit[offensive_board[missed_fg]], rebound_index[missed_fg][offensive_board[missed_fg]], STAT["oreb"]] += 1.0
            box[credit[~offensive_board[missed_fg]], rebound_index[missed_fg][~offensive_board[missed_fg]], STAT["dreb"]] += 1.0

        if np.any(turnover):
            box[rows[turnover], actor_index[turnover], STAT["tov"]] += 1.0
            stl_w = np.array([player.rates["stl"] for player in def_players], dtype=np.float64)
            stolen = turnover & (rng.random(n_sims) < np.clip(float(stl_w.sum()) / STEAL_SCALE, 0.25, 0.7))
            thief_slot = rng.choice(5, size=n_sims, p=stl_w / stl_w.sum())
            thief_index = offset[1 - offense] + defenders[thief_slot]
            credit = rows[stolen]
            box[credit, thief_index[stolen], STAT["stl"]] += 1.0

        if np.any(free_throw):
            attempts = rng.random((n_sims, 2)) < ft_pct[actor_slot][:, None]
            made_ft = attempts.sum(axis=1).astype(np.int16)
            box[rows[free_throw], actor_index[free_throw], STAT["fta"]] += 2.0
            box[rows[free_throw], actor_index[free_throw], STAT["ftm"]] += made_ft[free_throw]
            box[rows[free_throw], actor_index[free_throw], STAT["pts"]] += made_ft[free_throw]
            score[free_throw, offense] += made_ft[free_throw]
            fouler_slot = rng.integers(0, 5, size=n_sims)
            fouler_index = offset[1 - offense] + defenders[fouler_slot]
            box[rows[free_throw], fouler_index[free_throw], STAT["pf"]] += 1.0

        if offense == 0:
            home_slot += 1
        else:
            away_slot += 1
        clock -= SECONDS_PER_CHANCE
        if clock <= 0:
            period += 1
            clock = 300.0 if period > 4 else 720.0
        offense = 1 - offense

    for team_slot, rotation in enumerate(rotations):
        played = np.bincount(rotation.ravel(), minlength=len(rosters[team_slot]))
        for index, appearances in enumerate(played):
            box[:, offset[team_slot] + index, STAT["minutes"]] = appearances / slots * 48.0
    players = home + away
    return {
        "players": players,
        "mean": box.mean(axis=0),
        "scores": score,
        "home_win_prob": float(np.mean(score[:, 0] > score[:, 1])),
    }


def play_matchup(
    home_id: int,
    away_id: int,
    before: str,
    n_sims: int,
    seed: int,
    model_dir: Path | None = None,
    unavailable: set[int] | None = None,
) -> dict | None:
    prior = _prior()
    directory = model_dir or PLAYERS
    names = _names()
    positions = player_positions()
    home = project_roster(home_id, before, 0, directory, names, positions, prior, unavailable)
    away = project_roster(away_id, before, 1, directory, names, positions, prior, unavailable)
    if len(home) < 5 or len(away) < 5:
        return None
    rng = np.random.default_rng(seed)
    return simulate(home, away, n_sims, rng)
