"""Situation vectors built from what each player had done before the game."""

from __future__ import annotations

import numpy as np

# Counts kept per player, oldest games faded by DECAY each time they play.
# chances, used, shot2 attempts, shot2 makes, shot3 attempts, shot3 makes,
# free-throw attempts, free-throw makes, turnovers, rebounds, steals, blocks, assists.
N_COUNTS = 13
N_PROFILE = 8
# period, clock, margin, home offense, this player is on offense, starter.
N_STATE = 6
N_IN = N_STATE + N_PROFILE * 3
PRIOR_CHANCES = 100.0
DECAY = 0.99

PROFILE_NAMES = (
    "usage",
    "three_rate",
    "fg2",
    "fg3",
    "ft",
    "tov",
    "reb",
    "stock",
)


def empty_counts() -> np.ndarray:
    return np.zeros(N_COUNTS, dtype=np.float64)


def blend(numer: float, denom: float, prior: float, prior_n: float = PRIOR_CHANCES) -> float:
    return (numer + prior * prior_n) / (denom + prior_n)


def rates(counts: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Eight rates in PROFILE_NAMES order, shrunk toward the league prior."""
    chances = float(counts[0])
    used = float(counts[1])
    shot2_att = float(counts[2])
    shot2_made = float(counts[3])
    shot3_att = float(counts[4])
    shot3_made = float(counts[5])
    ft_att = float(counts[6])
    ft_made = float(counts[7])
    turnovers = float(counts[8])
    rebounds = float(counts[9])
    stocks = float(counts[10] + counts[11])
    out = np.empty(N_PROFILE, dtype=np.float32)
    out[0] = blend(used, chances, prior[0])
    out[1] = blend(shot3_att, shot2_att + shot3_att, prior[1])
    out[2] = blend(shot2_made, shot2_att, prior[2])
    out[3] = blend(shot3_made, shot3_att, prior[3])
    out[4] = blend(ft_made, ft_att, prior[4])
    out[5] = blend(turnovers, used, prior[5])
    out[6] = blend(rebounds, chances, prior[6])
    out[7] = blend(stocks, chances, prior[7])
    return out


def prior_from_totals(totals: np.ndarray) -> np.ndarray:
    """League rates from a single summed count vector."""
    return rates(totals, np.full(N_PROFILE, 0.2, dtype=np.float32))


def add_chance(counts: np.ndarray, *, used: bool, action: str, made: bool, ft_att: int, ft_made: int, turnover: bool) -> None:
    counts[0] += 1.0
    if not used:
        return
    counts[1] += 1.0
    if action == "shot2":
        counts[2] += 1.0
        counts[3] += float(made)
    elif action == "shot3":
        counts[4] += 1.0
        counts[5] += float(made)
    elif action == "freethrow":
        counts[6] += float(ft_att)
        counts[7] += float(ft_made)
    elif turnover:
        counts[8] += 1.0


# shot2, shot3, turnover, free-throw trip. Used when a player has no shot chart yet.
LEAGUE_MIX = np.array([0.46, 0.31, 0.12, 0.11], dtype=np.float64)


def outcome_rates(counts: np.ndarray, prior: np.ndarray) -> dict[str, float | np.ndarray]:
    """Possession rates from a player's own chance counts, shrunk toward the league."""
    chances = float(counts[0])
    used = float(counts[1])
    shot2_att = float(counts[2])
    shot2_made = float(counts[3])
    shot3_att = float(counts[4])
    shot3_made = float(counts[5])
    ft_att = float(counts[6])
    ft_made = float(counts[7])
    turnovers = float(counts[8])
    raw = np.array([shot2_att, shot3_att, turnovers, ft_att / 2.0], dtype=np.float64)
    mix = raw + LEAGUE_MIX * PRIOR_CHANCES
    mix = mix / mix.sum()
    return {
        "usage": blend(used, chances, float(prior[0])),
        "mix": mix.astype(np.float64),
        "fg2": blend(shot2_made, shot2_att, float(prior[2])),
        "fg3": blend(shot3_made, shot3_att, float(prior[3])),
        "ft_pct": blend(ft_made, ft_att, float(prior[4])),
        "reb": blend(float(counts[9]), chances, float(prior[6])),
        "stl": blend(float(counts[10]), chances, float(prior[7]) * 0.55),
        "blk": blend(float(counts[11]), chances, float(prior[7]) * 0.45),
        "ast": blend(float(counts[12]), chances, 0.02),
    }


def assemble(state: np.ndarray, own: np.ndarray, mates: np.ndarray, opponents: np.ndarray) -> np.ndarray:
    """Stack state and the three profile blocks. Leading dimensions are preserved."""
    return np.concatenate([state, own, mates, opponents], axis=-1).astype(np.float32, copy=False)
