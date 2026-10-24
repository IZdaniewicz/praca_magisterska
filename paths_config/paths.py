from __future__ import annotations

import os
from pathlib import Path


DATA_DIR = Path(r"C:\Users\Igor\Desktop\MAGISTERKA\chessengine")
STOCKFISH_PATH = Path(r"C:\Users\Igor\Desktop\MAGISTERKA\stockfish\stockfish.exe")

LICHESS_GAMES_2026_05_PATH = str(
    DATA_DIR / "lichess_db_standard_rated_2026-05.pgn.zst"
)
LICHESS_PUZZLE_PATH = str(DATA_DIR / "lichess_db_puzzle.csv.zst")
LICHESS_PUZZLE_CSV_PATH =  str(DATA_DIR /  "lichess_db_puzzle.csv")
LICHESS_EVALS_PATH = Path.joinpath(DATA_DIR,"lichess_db_eval.jsonl.zst")