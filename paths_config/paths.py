"""Portable locations for external Lichess datasets and the Stockfish binary."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]


def _data_dir() -> Path:
    configured = os.environ.get("MAIA3_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    local = PROJECT_DIR / "data"
    sibling = PROJECT_DIR.parent / "chessengine"
    return local if local.is_dir() or not sibling.is_dir() else sibling


DATA_DIR = _data_dir()


def _data_file(name: str) -> Path:
    candidate = DATA_DIR / name
    if not os.environ.get("MAIA3_DATA_DIR") and not candidate.is_file():
        for sibling in (PROJECT_DIR.parent / "chessengine" / name, PROJECT_DIR.parent / name):
            if sibling.is_file():
                return sibling
    return candidate


def _stockfish_path() -> Path:
    configured = os.environ.get("MAIA3_STOCKFISH_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    executable = "stockfish.exe" if os.name == "nt" else "stockfish"
    local = PROJECT_DIR / "bin" / executable
    sibling = PROJECT_DIR.parent / "stockfish" / executable
    if local.is_file():
        return local
    if sibling.is_file():
        return sibling
    on_path = shutil.which("stockfish")
    return Path(on_path) if on_path else local


STOCKFISH_PATH = Path("/home/injectmyrepo/igor_z_praca_magisterska/stockfish/stockfish-linux-x86-64-universal")
LICHESS_GAMES_2026_05_PATH = _data_file("lichess_db_standard_rated_2026-05.pgn.zst")
LICHESS_GAMES_2026_10_PATH = _data_file("lichess_db_standard_rated_2026-10.pgn.zst")
LICHESS_PUZZLE_PATH = _data_file("lichess_db_puzzle.csv.zst")
LICHESS_PUZZLE_CSV_PATH = _data_file("lichess_db_puzzle.csv")
LICHESS_EVALS_PATH = _data_file("lichess_db_eval.jsonl.zst")
