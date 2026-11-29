"""Simulate the slate scheduled for a day. Defaults to the day the script is run."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralbball.backtest import scheduled_slate
from neuralbball.game import STATS, play_matchup
from neuralbball.injuries import unavailable_ids
from neuralbball.paths import INJURIES, PROJECTIONS, ROOT

_LINE = ("minutes", "pts", "reb", "oreb", "dreb", "ast", "stl", "blk", "tov", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "pf")


def _write_game(folder: Path, info: dict, played: dict, sims: int, slate_day: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{info['gameId']}.csv"
    away_score = float(played["scores"][:, 1].mean())
    home_score = float(played["scores"][:, 0].mean())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "game_id",
                "game_date",
                "away_team",
                "home_team",
                "away_score",
                "home_score",
                "home_win_prob",
                "sims",
                "side",
                "team",
                "person_id",
                "name",
                *_LINE,
            ],
        )
        writer.writeheader()
        for index, player in enumerate(played["players"]):
            mean = played["mean"][index]
            side = "home" if player.team_slot == 0 else "away"
            team = f"{info['hometeamCity']} {info['hometeamName']}" if side == "home" else f"{info['awayteamCity']} {info['awayteamName']}"
            row = {
                "game_id": info["gameId"],
                "game_date": slate_day,
                "away_team": f"{info['awayteamCity']} {info['awayteamName']}",
                "home_team": f"{info['hometeamCity']} {info['hometeamName']}",
                "away_score": f"{away_score:.2f}",
                "home_score": f"{home_score:.2f}",
                "home_win_prob": f"{played['home_win_prob']:.4f}",
                "sims": sims,
                "side": side,
                "team": team,
                "person_id": player.person_id,
                "name": player.name,
            }
            for name in _LINE:
                row[name] = f"{float(mean[STATS.index(name)]):.2f}"
            writer.writerow(row)
    return path


def _print_side(info: dict, played: dict, team_slot: int) -> None:
    city = info["hometeamCity"] if team_slot == 0 else info["awayteamCity"]
    name = info["hometeamName"] if team_slot == 0 else info["awayteamName"]
    print(f"{city} {name}")
    print(f"{'Player':22} {'Min':>5} {'PTS':>6} {'REB':>5} {'AST':>5} {'STL':>5} {'BLK':>5} {'TOV':>5} {'FG':>9} {'3P':>7}")
    rows = [(index, player) for index, player in enumerate(played["players"]) if player.team_slot == team_slot]
    rows.sort(key=lambda item: played["mean"][item[0], 0], reverse=True)
    for index, player in rows:
        mean = played["mean"][index]
        if mean[0] < 1:
            continue
        fg = f"{mean[STATS.index('fgm')]:.1f}-{mean[STATS.index('fga')]:.1f}"
        threes = f"{mean[STATS.index('fg3m')]:.1f}-{mean[STATS.index('fg3a')]:.1f}"
        print(
            f"{player.name[:22]:22} {mean[0]:5.1f} {mean[STATS.index('pts')]:6.1f} "
            f"{mean[STATS.index('reb')]:5.1f} {mean[STATS.index('ast')]:5.1f} "
            f"{mean[STATS.index('stl')]:5.1f} {mean[STATS.index('blk')]:5.1f} "
            f"{mean[STATS.index('tov')]:5.1f} {fg:>9} {threes:>7}"
        )


def _print_game(info: dict, played: dict, sims: int) -> None:
    away_score = played["scores"][:, 1].mean()
    home_score = played["scores"][:, 0].mean()
    print(f"{info['awayteamCity']} at {info['hometeamCity']}  ({sims} sims)")
    print(f"Win probability home {played['home_win_prob']:.1%}")
    print(f"Score {away_score:.1f} - {home_score:.1f}")
    _print_side(info, played, 1)
    print()
    _print_side(info, played, 0)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate the scheduled slate for a day.")
    parser.add_argument("--date", default=date.today().isoformat(), help="Slate date, YYYY-MM-DD. Defaults to today.")
    parser.add_argument("--game-id", help="Simulate one scheduled game instead of the whole slate.")
    parser.add_argument("--sims", type=int, default=10_000)
    args = parser.parse_args()
    if not INJURIES.exists():
        raise SystemExit(f"Missing {INJURIES.name}. Run scripts/parse_injuries.py first.")
    slate_day = date.fromisoformat(args.date)
    sitting = unavailable_ids(slate_day)
    games = scheduled_slate(args.date)
    if args.game_id:
        games = games.filter(games["gameId"] == args.game_id)
    if games.height == 0:
        raise SystemExit(f"No scheduled games on {args.date}.")
    folder = PROJECTIONS / args.date
    print(f"{args.date}  {games.height} game{'s' if games.height != 1 else ''}  {len(sitting)} players out  {args.sims} sims")
    for index, info in enumerate(games.iter_rows(named=True)):
        home_id = int(float(info["hometeamId"]))
        away_id = int(float(info["awayteamId"]))
        played = play_matchup(home_id, away_id, args.date, args.sims, seed=1 + index, unavailable=sitting)
        if played is None:
            print(f"Skipped {info['awayteamCity']} at {info['hometeamCity']}; roster was short.\n")
            continue
        path = _write_game(folder, info, played, args.sims, args.date)
        _print_game(info, played, args.sims)
        print(f"Wrote {path}")
        print()
    _publish(args.date)


def _git_executable() -> str:
    """Python started from PowerShell does not see the Git Bash copy of git."""
    found = shutil.which("git")
    if found:
        return found
    roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
        Path(os.environ.get("LocalAppData", "")) / "Programs",
    ]
    for root in roots:
        for relative in (
            Path("Git") / "cmd" / "git.exe",
            Path("Git") / "bin" / "git.exe",
            Path("Git") / "mingw64" / "bin" / "git.exe",
        ):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate)
    raise SystemExit("Git was not found, so the projections were not published.")


def _git_env(git: str) -> dict[str, str]:
    env = os.environ.copy()
    install = Path(git).resolve().parent
    if install.name == "bin" and install.parent.name in {"mingw64", "usr"}:
        install = install.parent.parent
    elif install.name in {"cmd", "bin"}:
        install = install.parent
    extra = [install / "cmd", install / "mingw64" / "bin", install / "usr" / "bin"]
    prefix = os.pathsep.join(str(path) for path in extra if path.is_dir())
    if prefix:
        env["PATH"] = prefix + os.pathsep + env.get("PATH", "")
    return env


def _git(git: str, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([git, *args], cwd=ROOT, env=env, check=False)


def _publish(slate_day: str) -> None:
    """Commit the slate that was just written and push it to origin."""
    folder = PROJECTIONS / slate_day
    if not folder.exists():
        return
    git = _git_executable()
    env = _git_env(git)
    relative = folder.relative_to(ROOT).as_posix()
    added = _git(git, env, "add", "--", relative)
    if added.returncode != 0:
        raise SystemExit(added.stderr.decode() if added.stderr else "git add failed")
    staged = _git(git, env, "diff", "--cached", "--quiet", "--", relative)
    if staged.returncode != 0:
        committed = _git(git, env, "commit", "-m", f"Publish {slate_day} projections.", "--", relative)
        if committed.returncode != 0:
            raise SystemExit(committed.stderr.decode() if committed.stderr else "git commit failed")
    pushed = _git(git, env, "push", "-u", "origin", "HEAD")
    if pushed.returncode != 0:
        raise SystemExit(pushed.stderr.decode() if pushed.stderr else "git push failed")
    print(f"Pushed {slate_day} projections.")


if __name__ == "__main__":
    main()
