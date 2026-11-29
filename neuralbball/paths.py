"""Locations for raw tables, derived possessions, and model checkpoints."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
POSSESSIONS = ROOT / "data" / "possessions.parquet"
PLAYER_GAMES = ROOT / "data" / "player_games.parquet"
MODELS = ROOT / "data" / "models"
PROTOTYPES = MODELS / "prototypes"
PLAYERS = MODELS / "players"
CANDIDATES = MODELS / "candidates"
PREVIOUS = MODELS / "previous"
BACKTESTS = ROOT / "data" / "backtests"
PROJECTIONS = ROOT / "data" / "projections"
MANIFEST = MODELS / "manifest.json"

PLAY_BY_PLAY = RAW / "PlayByPlay.csv"
BOX_SCORES = RAW / "PlayerStatistics.csv"
BOX_EXTENDED = RAW / "PlayerStatisticsExtended.csv"
PLAYER_DIRECTORY = RAW / "Players.csv"
GAME_RESULTS = RAW / "Games.csv"
INJURIES_TEXT = RAW / "injuries.txt"
INJURIES = RAW / "injuries.csv"
