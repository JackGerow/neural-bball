"""Turn play-by-play into one row per shot, turnover, or free-throw trip.

Each row is a chance inside a possession. The actor is the player who shot,
turned it over, or took the free throws. The ten lineup ids are the players
on the floor when the chance started. A new possession id starts when the
ball changes teams.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from neuralbball.paths import (
    BOX_EXTENDED,
    BOX_SCORES,
    GAME_RESULTS,
    PLAY_BY_PLAY,
    PLAYER_GAMES,
    POSSESSIONS,
)

# Chances on or after this date are the 2024-25 season, 2025-26, and 2026-27.
SEASON_START = "2024-10-01"

_PBP_COLUMNS = [
    "gameId",
    "gameDateTimeEst",
    "gameType",
    "period",
    "clock",
    "orderNumber",
    "actionType",
    "subType",
    "personId",
    "playerteamId",
    "shotResult",
    "shotValue",
    "assistPersonId",
    "blockPersonId",
    "stealPersonId",
    "foulDrawnPersonId",
    "qualifiers",
    "description",
    "scoreHome",
    "scoreAway",
]

_BOX_PROFILE = {
    "usagePercentage": "box_usage",
    "percentFieldGoalAttempts2Point": "box_fg2_share",
    "percentFieldGoalAttempts3Point": "box_fg3_share",
    "percentPointsInPaint": "box_paint_share",
    "percentAssistedFieldGoalsMade": "box_assisted",
    "offensiveReboundPercentage": "box_oreb_pct",
    "defensiveReboundPercentage": "box_dreb_pct",
    "trueShootingPercentage": "box_ts",
    "pace": "box_pace",
}


def clock_seconds(value: str | None) -> float:
    """Parse an ISO duration such as PT11M48.00S into seconds left in the period."""
    if not value or not value.startswith("PT") or not value.endswith("S"):
        return 0.0
    body = value[2:-1]
    if "M" not in body:
        return float(body or 0)
    minutes, seconds = body.split("M", 1)
    return int(minutes or 0) * 60 + float(seconds or 0)


def _num(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _pid(value: str | None) -> int:
    parsed = _num(value)
    return parsed if parsed else 0


def _ft_awarded(qualifiers: str | None) -> int:
    if not qualifiers:
        return 0
    for part in qualifiers.split("|"):
        if len(part) >= 11 and part.endswith("freethrow") and part[0].isdigit():
            return int(part[0])
    return 0


def _ft_count(sub_type: str | None) -> tuple[int, int] | None:
    if not sub_type or " of " not in sub_type:
        return None
    made_n, total = sub_type.split(" of ", 1)
    if made_n.isdigit() and total.isdigit():
        return int(made_n), int(total)
    return None


def _five(players: set[int]) -> tuple[list[int], bool]:
    ids = sorted(player for player in players if player)
    ok = len(ids) == 5
    if len(ids) < 5:
        ids = ids + [0] * (5 - len(ids))
    return ids[:5], ok


def _blank_chance() -> dict:
    return {
        "actor_id": 0,
        "action": "",
        "result": "",
        "points": 0,
        "assisted": 0,
        "assist_id": 0,
        "blocked": 0,
        "block_id": 0,
        "steal_id": 0,
        "rebound_type": "",
        "rebound_id": 0,
        "ft_att": 0,
        "ft_made": 0,
        "ends_possession": 1,
        "period": 1,
        "clock_sec": 0.0,
        "margin": 0.0,
        "offense_id": 0,
        "defense_id": 0,
        "off": [0, 0, 0, 0, 0],
        "deff": [0, 0, 0, 0, 0],
        "lineup_ok": 0,
    }


class _GameParser:
    def __init__(self, home_id: int, away_id: int, starters: dict[int, set[int]], team_of: dict[int, int]):
        self.home_id = home_id
        self.away_id = away_id
        self.team_of = team_of
        self.lineup = {
            home_id: set(starters.get(home_id, set())),
            away_id: set(starters.get(away_id, set())),
        }
        self.chances: list[dict] = []
        self.possession_id = 0
        self.pending: dict | None = None
        self.free_throws: dict | None = None
        self._and_one: dict | None = None
        self.prev_home = 0
        self.prev_away = 0

    def parse(self, events: list[tuple]) -> list[dict]:
        for event in events:
            self._event(event)
        self._flush_pending(ends=True)
        self._finish_free_throws()
        return self.chances

    def _event(self, event: tuple) -> None:
        (
            period,
            clock,
            action,
            sub_type,
            person_raw,
            team_raw,
            shot_result,
            shot_value,
            assist_raw,
            block_raw,
            steal_raw,
            drawn_raw,
            qualifiers,
            description,
            score_home,
            score_away,
        ) = event
        person = _pid(person_raw)
        team = _pid(team_raw)
        if person and team:
            self.team_of[person] = team
        if action == "substitution":
            self._substitute(sub_type, person, team)
            return
        if action == "period" and sub_type == "end":
            self._flush_pending(ends=True)
            self._finish_free_throws()
        if action in {"2pt", "3pt", "heave"}:
            self._shot(period, clock, action, person, team, shot_result, shot_value, assist_raw, block_raw)
        elif action == "turnover":
            self._turnover(period, clock, sub_type or "", person, team, steal_raw)
        elif action == "foul":
            self._foul(period, clock, sub_type or "", description or "", qualifiers or "", person, _pid(drawn_raw))
        elif action == "freethrow":
            self._free_throw(period, clock, sub_type or "", person, team, shot_result)
        elif action == "rebound":
            self._rebound(sub_type or "", person, team)
        self._remember_score(score_home, score_away)

    def _remember_score(self, score_home: str | None, score_away: str | None) -> None:
        home = _num(score_home)
        away = _num(score_away)
        if home is not None and away is not None:
            self.prev_home = home
            self.prev_away = away

    def _margin(self, offense: int) -> float:
        if offense == self.home_id:
            return float(self.prev_home - self.prev_away)
        if offense == self.away_id:
            return float(self.prev_away - self.prev_home)
        return 0.0

    def _substitute(self, sub_type: str | None, person: int, team: int) -> None:
        team = team or self.team_of.get(person, 0)
        if team not in self.lineup or not person:
            return
        if sub_type == "out":
            self.lineup[team].discard(person)
        elif sub_type == "in":
            self.lineup[team].add(person)

    def _snapshot(self, offense: int) -> tuple[list[int], list[int], int, int]:
        defense = self.away_id if offense == self.home_id else self.home_id
        if offense not in self.lineup or defense not in self.lineup:
            return [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], defense, 0
        off, off_ok = _five(self.lineup[offense])
        deff, def_ok = _five(self.lineup[defense])
        return off, deff, defense, int(off_ok and def_ok)

    def _begin(self, period, clock, offense: int, actor: int, action: str, result: str) -> dict:
        off, deff, defense, ok = self._snapshot(offense)
        chance = _blank_chance()
        chance.update(
            {
                "actor_id": actor,
                "action": action,
                "result": result,
                "period": _num(period) or 1,
                "clock_sec": clock_seconds(clock),
                "margin": self._margin(offense),
                "offense_id": offense,
                "defense_id": defense,
                "off": off,
                "deff": deff,
                "lineup_ok": ok,
            }
        )
        return chance

    def _append(self, chance: dict, ends: bool) -> None:
        chance["ends_possession"] = int(ends)
        chance["possession_id"] = self.possession_id
        self.chances.append(chance)
        if ends:
            self.possession_id += 1

    def _flush_pending(self, ends: bool) -> None:
        if self.pending is None:
            return
        self._append(self.pending, ends)
        self.pending = None

    def _finish_free_throws(self) -> None:
        trip = self.free_throws
        if trip is None:
            return
        self.free_throws = None
        chance = trip["chance"]
        chance["ft_att"] = trip["att"]
        chance["ft_made"] = trip["made"]
        chance["points"] += trip["made"]
        if trip["attached"]:
            return
        self._append(chance, True)

    def _shot(self, period, clock, action, person, team, shot_result, shot_value, assist_raw, block_raw) -> None:
        self._finish_free_throws()
        self._flush_pending(ends=True)
        offense = team or self.team_of.get(person, 0)
        kind = "shot3" if action in {"3pt", "heave"} else "shot2"
        made = shot_result == "Made"
        value = _num(shot_value)
        if value not in {2, 3}:
            value = 3 if kind == "shot3" else 2
        chance = self._begin(period, clock, offense, person, kind, "made" if made else "missed")
        chance["points"] = value if made else 0
        assist = _pid(assist_raw)
        block = _pid(block_raw)
        chance["assisted"] = int(bool(assist))
        chance["assist_id"] = assist
        chance["blocked"] = int(bool(block))
        chance["block_id"] = block
        if made:
            self._append(chance, True)
            self.pending = None
            self._and_one = chance
        else:
            self.pending = chance
            self._and_one = None

    def _turnover(self, period, clock, sub_type, person, team, steal_raw) -> None:
        self._finish_free_throws()
        # A shot that goes out of bounds is already the missed field goal.
        if self.pending is not None and sub_type == "out-of-bounds" and person == self.pending["actor_id"]:
            self._flush_pending(ends=True)
            return
        self._flush_pending(ends=True)
        offense = team or self.team_of.get(person, 0)
        chance = self._begin(period, clock, offense, person, "turnover", sub_type or "turnover")
        chance["steal_id"] = _pid(steal_raw)
        self._append(chance, True)
        self._and_one = None

    def _foul(self, period, clock, sub_type, description, qualifiers, fouler, drawn) -> None:
        if sub_type == "offensive":
            return
        awarded = _ft_awarded(qualifiers)
        if not awarded or not drawn:
            self._and_one = None
            return
        and_one = self._and_one
        if and_one is not None and and_one["actor_id"] == drawn and awarded == 1:
            self.free_throws = {"chance": and_one, "att": 0, "made": 0, "need": 1, "attached": True}
            self._and_one = None
            return
        shooting = "shooting" in description.lower()
        if self.pending is not None and shooting and self.pending["actor_id"] == drawn:
            self.free_throws = {"chance": self.pending, "att": 0, "made": 0, "need": awarded, "attached": False}
            self.pending = None
            return
        self._flush_pending(ends=True)
        offense = self.team_of.get(drawn, 0)
        chance = self._begin(period, clock, offense, drawn, "freethrow", "trip")
        self.free_throws = {"chance": chance, "att": 0, "made": 0, "need": awarded, "attached": False}
        self._and_one = None

    def _free_throw(self, period, clock, sub_type, person, team, shot_result) -> None:
        if self.free_throws is None:
            offense = team or self.team_of.get(person, 0)
            chance = self._begin(period, clock, offense, person, "freethrow", "trip")
            self.free_throws = {"chance": chance, "att": 0, "made": 0, "need": 1, "attached": False}
        trip = self.free_throws
        trip["att"] += 1
        trip["made"] += int(shot_result == "Made")
        progress = _ft_count(sub_type)
        if progress is not None:
            trip["need"] = progress[1]
            done = progress[0] >= progress[1]
        else:
            done = trip["att"] >= trip["need"]
        if done:
            self._finish_free_throws()

    def _rebound(self, sub_type: str, person: int, team: int) -> None:
        if self.pending is None:
            return
        offense = self.pending["offense_id"]
        if sub_type == "offensive":
            offensive = True
        elif sub_type == "defensive":
            offensive = False
        else:
            offensive = bool(team) and team == offense
        self.pending["rebound_type"] = "offensive" if offensive else "defensive"
        self.pending["rebound_id"] = person
        self._flush_pending(ends=not offensive)


def _starters_and_teams(box: pl.DataFrame) -> tuple[dict[str, dict[int, set[int]]], dict[str, dict[int, int]], dict[str, tuple[int, int]]]:
    """Per game: five starters by team, person-to-team, and the two team ids."""
    pool: dict[str, dict[int, list[tuple[int, float, int]]]] = {}
    teams: dict[str, dict[int, int]] = {}
    matchup: dict[str, tuple[int, int]] = {}
    for game_id, person_raw, team_raw, role, minutes in box.select(
        ["gameId", "personId", "playerteamId", "startingPosition", "numMinutes"]
    ).iter_rows():
        person = _pid(person_raw)
        team = _pid(team_raw)
        if not person or not team:
            continue
        teams.setdefault(game_id, {})[person] = team
        pool.setdefault(game_id, {}).setdefault(team, []).append((person, _minutes(minutes), int(bool(role))))
        pair = matchup.get(game_id)
        if pair is None:
            matchup[game_id] = (team, 0)
        elif team not in pair:
            matchup[game_id] = (pair[0], team)
    starters: dict[str, dict[int, set[int]]] = {}
    for game_id, by_team in pool.items():
        starters[game_id] = {}
        for team, players in by_team.items():
            ranked = sorted(players, key=lambda item: (item[2], item[1]), reverse=True)
            starters[game_id][team] = {person for person, _minutes_played, _started in ranked[:5]}
    return starters, teams, matchup


def _load_box(path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(path, infer_schema_length=0)
        .filter(pl.col("gameDateTimeEst") >= SEASON_START)
        .select(
            [
                "gameId",
                "gameDateTimeEst",
                "personId",
                "playerteamId",
                "opponentteamId",
        "numMinutes",
        "startingPosition",
        "home",
        "gameType",
    ]
        )
        .collect()
    )


def _load_extended(path: Path) -> pl.DataFrame:
    columns = ["gameId", "personId", *_BOX_PROFILE]
    return (
        pl.scan_csv(path, infer_schema_length=0)
        .filter(pl.col("gameDateTimeEst") >= SEASON_START)
        .select(columns)
        .collect()
    )


def _load_results(path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(path, infer_schema_length=0)
        .filter(pl.col("gameDateTimeEst") >= SEASON_START)
        .select(["gameId", "hometeamId", "awayteamId", "homeScore", "awayScore"])
        .collect()
    )


def _load_events(path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(path, infer_schema_length=0)
        .select(_PBP_COLUMNS)
        .with_columns(pl.col("orderNumber").cast(pl.Int64, strict=False))
        .sort(["gameId", "orderNumber"])
        .collect()
    )


def _minutes(value: str | None) -> float:
    if value is None or value == "":
        return 0.0
    if ":" in value:
        minutes, seconds = value.split(":", 1)
        try:
            return int(minutes) + float(seconds) / 60.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def build_player_games(box: pl.DataFrame, extended: pl.DataFrame) -> pl.DataFrame:
    """One row per player appearance, including the same-game shot profile."""
    profiles = extended.rename({"gameId": "game_id", "personId": "person_id", **_BOX_PROFILE})
    numeric = list(_BOX_PROFILE.values())
    profiles = profiles.with_columns(
        [pl.col(name).cast(pl.Float64, strict=False) for name in numeric]
        + [pl.col("person_id").cast(pl.Int64, strict=False)]
    )
    profiles = profiles.unique(subset=["game_id", "person_id"], keep="first")
    rows = {
        "game_id": [],
        "game_date": [],
        "person_id": [],
        "team_id": [],
        "opponent_id": [],
        "minutes": [],
        "role": [],
        "starter": [],
        "game_type": [],
    }
    for game_id, when, person, team, opponent, minutes, role, game_type in box.select(
        ["gameId", "gameDateTimeEst", "personId", "playerteamId", "opponentteamId", "numMinutes", "startingPosition", "gameType"]
    ).iter_rows():
        rows["game_id"].append(game_id)
        rows["game_date"].append(when)
        rows["person_id"].append(_pid(person))
        rows["team_id"].append(_pid(team))
        rows["opponent_id"].append(_pid(opponent))
        rows["minutes"].append(_minutes(minutes))
        rows["role"].append(role or "")
        rows["starter"].append(int(bool(role)))
        rows["game_type"].append(game_type or "")
    appearances = pl.DataFrame(rows).unique(subset=["game_id", "person_id"], keep="first")
    return appearances.join(profiles, on=["game_id", "person_id"], how="left")


def parse_games(events: pl.DataFrame, box: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    starters, team_of, matchup = _starters_and_teams(box)
    home_of = {_pid_str(game): _pid(home) for game, home in results.select(["gameId", "hometeamId"]).iter_rows()}
    away_of = {_pid_str(game): _pid(away) for game, away in results.select(["gameId", "awayteamId"]).iter_rows()}
    columns = {name: [] for name in _CHANCE_COLUMNS}
    payload = events.select(
        [
            "gameId",
            "gameDateTimeEst",
            "gameType",
            "period",
            "clock",
            "actionType",
            "subType",
            "personId",
            "playerteamId",
            "shotResult",
            "shotValue",
            "assistPersonId",
            "blockPersonId",
            "stealPersonId",
            "foulDrawnPersonId",
            "qualifiers",
            "description",
            "scoreHome",
            "scoreAway",
        ]
    ).iter_rows()
    current = None
    parser = None
    meta = ("", "", "")
    buffered: list[tuple] = []

    def flush() -> None:
        nonlocal buffered
        if parser is None:
            buffered = []
            return
        for chance in parser.parse(buffered):
            _store(columns, meta, chance)
        buffered = []

    for row in payload:
        game_id = row[0]
        if game_id != current:
            flush()
            current = game_id
            meta = (game_id, row[1], row[2] or "")
            home = home_of.get(game_id) or matchup.get(game_id, (0, 0))[0]
            away = away_of.get(game_id) or matchup.get(game_id, (0, 0))[1]
            if home and away and home == away:
                away = 0
            if home and not away:
                teams = list(starters.get(game_id, {}))
                away = next((team for team in teams if team != home), 0)
            parser = _GameParser(home, away, starters.get(game_id, {}), dict(team_of.get(game_id, {})))
        buffered.append(row[3:])
    flush()
    return pl.DataFrame(columns)


def _pid_str(value: str | None) -> str:
    return "" if value is None else str(value)


_CHANCE_COLUMNS = [
    "game_id",
    "game_date",
    "game_type",
    "possession_id",
    "period",
    "clock_sec",
    "margin",
    "offense_id",
    "defense_id",
    "home_id",
    "actor_id",
    "action",
    "result",
    "points",
    "assisted",
    "assist_id",
    "blocked",
    "block_id",
    "steal_id",
    "rebound_type",
    "rebound_id",
    "ft_att",
    "ft_made",
    "ends_possession",
    "lineup_ok",
    "off_1",
    "off_2",
    "off_3",
    "off_4",
    "off_5",
    "def_1",
    "def_2",
    "def_3",
    "def_4",
    "def_5",
]


def _store(columns: dict[str, list], meta: tuple[str, str, str], chance: dict) -> None:
    game_id, when, game_type = meta
    columns["game_id"].append(game_id)
    columns["game_date"].append(when)
    columns["game_type"].append(game_type)
    columns["possession_id"].append(chance["possession_id"])
    columns["period"].append(chance["period"])
    columns["clock_sec"].append(chance["clock_sec"])
    columns["margin"].append(chance["margin"])
    columns["offense_id"].append(chance["offense_id"])
    columns["defense_id"].append(chance["defense_id"])
    columns["home_id"].append(0)
    columns["actor_id"].append(chance["actor_id"])
    columns["action"].append(chance["action"])
    columns["result"].append(chance["result"])
    columns["points"].append(chance["points"])
    columns["assisted"].append(chance["assisted"])
    columns["assist_id"].append(chance["assist_id"])
    columns["blocked"].append(chance["blocked"])
    columns["block_id"].append(chance["block_id"])
    columns["steal_id"].append(chance["steal_id"])
    columns["rebound_type"].append(chance["rebound_type"])
    columns["rebound_id"].append(chance["rebound_id"])
    columns["ft_att"].append(chance["ft_att"])
    columns["ft_made"].append(chance["ft_made"])
    columns["ends_possession"].append(chance["ends_possession"])
    columns["lineup_ok"].append(chance["lineup_ok"])
    for index, value in enumerate(chance["off"], start=1):
        columns[f"off_{index}"].append(value)
    for index, value in enumerate(chance["deff"], start=1):
        columns[f"def_{index}"].append(value)


def _attach_home(chances: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    homes = results.select(
        pl.col("gameId").alias("game_id"),
        pl.col("hometeamId").cast(pl.Int64, strict=False).alias("home_id"),
    )
    return chances.drop("home_id").join(homes, on="game_id", how="left").with_columns(pl.col("home_id").fill_null(0))


def _attach_actor_box(chances: pl.DataFrame, appearances: pl.DataFrame) -> pl.DataFrame:
    actor = appearances.select(
        [
            "game_id",
            pl.col("person_id").alias("actor_id"),
            pl.col("minutes").alias("actor_minutes"),
            pl.col("role").alias("actor_role"),
            pl.col("opponent_id"),
            *[column for column in appearances.columns if column.startswith("box_")],
        ]
    )
    return chances.join(actor, on=["game_id", "actor_id"], how="left")


def score_check(chances: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    """Compare reconstructed team points with the official final score."""
    points = chances.group_by(["game_id", "offense_id"]).agg(pl.col("points").sum().alias("parsed"))
    official = results.select(
        [
            pl.col("gameId").alias("game_id"),
            pl.col("hometeamId").cast(pl.Int64, strict=False).alias("team_id"),
            pl.col("homeScore").cast(pl.Float64, strict=False).alias("official"),
        ]
    ).vstack(
        results.select(
            [
                pl.col("gameId").alias("game_id"),
                pl.col("awayteamId").cast(pl.Int64, strict=False).alias("team_id"),
                pl.col("awayScore").cast(pl.Float64, strict=False).alias("official"),
            ]
        )
    )
    return (
        official.join(points, left_on=["game_id", "team_id"], right_on=["game_id", "offense_id"], how="left")
        .with_columns(pl.col("parsed").fill_null(0))
        .with_columns((pl.col("parsed") - pl.col("official")).abs().alias("abs_error"))
    )


def build(pbp_path: Path | None = None, out_path: Path | None = None) -> pl.DataFrame:
    """Parse the recent play-by-play CSV and write possessions plus player-games."""
    events = _load_events(pbp_path or PLAY_BY_PLAY)
    box = _load_box(BOX_SCORES)
    extended = _load_extended(BOX_EXTENDED)
    results = _load_results(GAME_RESULTS)
    print(f"Parsing {events.height:,} events", flush=True)
    chances = parse_games(events, box, results)
    chances = _attach_home(chances, results)
    appearances = build_player_games(box, extended)
    game_types = appearances.group_by("game_id").agg(pl.col("game_type").drop_nulls().first().alias("box_game_type"))
    chances = (
        chances.join(game_types, on="game_id", how="left")
        .with_columns(
            pl.when(pl.col("game_type").fill_null("") == "")
            .then(pl.col("box_game_type"))
            .otherwise(pl.col("game_type"))
            .alias("game_type")
        )
        .drop("box_game_type")
    )
    chances = _attach_actor_box(chances, appearances)
    destination = out_path or POSSESSIONS
    destination.parent.mkdir(parents=True, exist_ok=True)
    chances.write_parquet(destination)
    PLAYER_GAMES.parent.mkdir(parents=True, exist_ok=True)
    appearances.write_parquet(PLAYER_GAMES)
    check = score_check(chances, results)
    ranked = check.sort("abs_error", descending=True)
    print(
        f"Wrote {chances.height:,} chances to {destination}",
        flush=True,
    )
    print(
        f"Score check  mean abs error {check['abs_error'].mean():.2f}"
        f"  median {check['abs_error'].median():.2f}"
        f"  within 3 points {(check['abs_error'] <= 3).mean():.1%}",
        flush=True,
    )
    print(ranked.head(5), flush=True)
    return chances
