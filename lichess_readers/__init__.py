"""Kompaktowe pobieranie i modelowanie danych z bazy Lichess."""

from .lichess_io import (
    EVALUATIONS_URL,
    PUZZLES_URL,
    download_evaluations,
    download_file,
    download_prefix,
    download_puzzles,
    download_standard_games,
    open_text,
    standard_games_url,
)
from .models import EngineAnalysis, Game, Position, PrincipalVariation, Puzzle, Score
from .readers import (
    iter_evaluations,
    iter_games,
    iter_positions,
    iter_puzzles,
    load_evaluations,
    load_games,
    load_positions,
    load_puzzles,
)

__all__ = [
    "EVALUATIONS_URL",
    "PUZZLES_URL",
    "EngineAnalysis",
    "Game",
    "Position",
    "PrincipalVariation",
    "Puzzle",
    "Score",
    "download_evaluations",
    "download_file",
    "download_prefix",
    "download_puzzles",
    "download_standard_games",
    "iter_evaluations",
    "iter_games",
    "iter_positions",
    "iter_puzzles",
    "load_evaluations",
    "load_games",
    "load_positions",
    "load_puzzles",
    "open_text",
    "standard_games_url",
]

