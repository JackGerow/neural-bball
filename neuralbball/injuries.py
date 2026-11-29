"""Read the injury report and decide who sits on a given slate."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import polars as pl

from neuralbball.paths import INJURIES, INJURIES_TEXT, PLAYER_DIRECTORY, RAW

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_COLUMNS = ["team", "team_id", "person_id", "name", "pos", "est_return", "status", "comment"]


def _return_date(text: str, slate: date) -> date | None:
    parts = text.replace(",", " ").split()
    if len(parts) < 2:
        return None
    month = _MONTHS.get(parts[0][:3].lower())
    if month is None or not parts[1].isdigit():
        return None
    year = slate.year + 1 if month < 7 <= slate.month else slate.year
    try:
        return date(year, month, int(parts[1]))
    except ValueError:
        return None


def _name_options(name: str) -> list[tuple[str, str]]:
    parts = name.replace(".", "").replace("'", "").split()
    options: list[tuple[str, str]] = []
    if len(parts) >= 2:
        options.append((parts[0], " ".join(parts[1:])))
        options.append((" ".join(parts[:-1]), parts[-1]))
    if len(parts) >= 3 and parts[-1].lower() in _SUFFIXES:
        options.append((parts[0], parts[-2]))
        options.append((" ".join(parts[:-1]), parts[-2]))
    return [(first.lower(), last.lower()) for first, last in options]


def _player_index() -> dict[tuple[str, str], int]:
    frame = pl.read_csv(
        PLAYER_DIRECTORY,
        columns=["personId", "firstName", "lastName"],
        schema_overrides={"personId": pl.Utf8, "firstName": pl.Utf8, "lastName": pl.Utf8},
        infer_schema_length=0,
    )
    index: dict[tuple[str, str], int] = {}
    for person, first, last in frame.iter_rows():
        try:
            person_id = int(float(person))
        except (TypeError, ValueError):
            continue
        key = ((first or "").replace(".", "").replace("'", "").lower(), (last or "").replace(".", "").replace("'", "").lower())
        index.setdefault(key, person_id)
    return index


def _team_ids() -> dict[str, int]:
    ids: dict[str, int] = {}
    sources = [
        (RAW / "Games.csv", ("hometeamId", "hometeamCity", "hometeamName")),
        (RAW / "LeagueSchedule26_27.csv", ("homeTeamId", "homeTeamCity", "homeTeamName")),
    ]
    for path, columns in sources:
        if not path.exists():
            continue
        frame = pl.read_csv(
            path,
            columns=list(columns),
            schema_overrides={column: pl.Utf8 for column in columns},
            infer_schema_length=0,
        )
        for team_id, city, name in frame.unique(subset=[columns[0]]).iter_rows():
            try:
                ids[f"{city} {name}"] = int(float(team_id))
            except (TypeError, ValueError):
                continue
    return ids


def parse_report(path: Path | None = None) -> list[dict]:
    """Turn the tab-separated injury report into one row per player."""
    text = (path or INJURIES_TEXT).read_text(encoding="utf-8")
    players = _player_index()
    teams = _team_ids()
    team = ""
    rows: list[dict] = []
    seen_header = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "\t" not in line:
            if line != team:
                team = line
                seen_header = False
            continue
        if line.startswith("NAME\t"):
            seen_header = True
            continue
        if not seen_header:
            continue
        name, pos, est_return, status, comment = (line.split("\t") + [""] * 5)[:5]
        person_id = 0
        for option in _name_options(name):
            if option in players:
                person_id = players[option]
                break
        if person_id == 0:
            parts = name.replace(".", "").replace("'", "").split()
            if len(parts) == 2:
                person_id = players.get((parts[1].lower(), parts[0].lower()), 0)
        rows.append(
            {
                "team": team,
                "team_id": teams.get(team, 0),
                "person_id": person_id,
                "name": name,
                "pos": pos,
                "est_return": est_return,
                "status": status,
                "comment": comment,
            }
        )
    return rows


def write_csv(rows: list[dict] | None = None, destination: Path | None = None) -> Path:
    parsed = rows if rows is not None else parse_report()
    path = destination or INJURIES
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(parsed)
    return path


def is_out(status: str, comment: str, est_return: str, slate: date) -> bool:
    """Whether this report row keeps the player off the floor on `slate`."""
    text = comment.lower()
    weekday = slate.strftime("%A").lower()
    about_today = weekday in text
    other_day = any(day in text for day in _WEEKDAYS if day != weekday)
    upgraded = any(phrase in text for phrase in ("questionable", "probable", "available", "isn't listed", "is not listed", "will be available"))
    ruled_out = any(
        phrase in text
        for phrase in (
            "ruled out",
            "won't play",
            "will not play",
            "won't be available",
            "not be available",
            "inactive list",
            "season-ending",
            "next three",
            "next two",
            "miss the team's next",
        )
    )
    if upgraded and (about_today or not ruled_out):
        return False
    if about_today and ruled_out:
        return True
    if other_day and not about_today:
        ruled_out = False
    if status.lower() == "out":
        expected = _return_date(est_return, slate)
        if expected is None:
            return True
        if expected > slate:
            return True
        if expected < slate:
            return True
        return not upgraded
    if ruled_out and ("next" in text or about_today):
        return True
    return False


def unavailable_ids(slate: date, path: Path | None = None) -> set[int]:
    """Player ids who should not be in the rotation on `slate`."""
    source = path or INJURIES
    if not source.exists():
        return set()
    frame = pl.read_csv(
        source,
        schema_overrides={column: pl.Utf8 for column in _COLUMNS},
        infer_schema_length=0,
    )
    sitting: set[int] = set()
    for person, status, comment, est_return in frame.select(["person_id", "status", "comment", "est_return"]).iter_rows():
        try:
            person_id = int(float(person))
        except (TypeError, ValueError):
            continue
        if person_id and is_out(status or "", comment or "", est_return or "", slate):
            sitting.add(person_id)
    return sitting
