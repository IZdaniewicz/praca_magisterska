"""Persistent, lossless storage of the board planes consumed by MAIA3."""

from contextlib import closing
from pathlib import Path
import sqlite3

import chess
from maia3.dataset import tokenize_board
import numpy as np
import torch


class BoardTokenCache:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "board-tokens-v1.sqlite"

    def encode(self, samples) -> torch.Tensor:
        # tokenize_board uses the piece placement and mirrors Black to move.
        # Castling rights, EP and the move counters are not token channels.
        keys = [" ".join(row.fen.split(maxsplit=2)[:2]) for row in samples]
        result = np.empty((len(keys), 64), dtype=np.uint8)
        channels = np.arange(1, 13, dtype=np.float32)
        with closing(sqlite3.connect(self.path, timeout=60)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS boards "
                       "(position TEXT PRIMARY KEY, squares BLOB NOT NULL) WITHOUT ROWID")
            for start in range(0, len(keys), 500):
                batch = keys[start:start + 500]
                unique = dict.fromkeys(batch)
                marks = ",".join("?" for _ in unique)
                boards = dict(db.execute(
                    f"SELECT position, squares FROM boards WHERE position IN ({marks})", tuple(unique)
                ))
                missing = []
                for key in unique.keys() - boards.keys():
                    board = chess.Board(key + " - - 0 1")
                    planes = tokenize_board(board).numpy()
                    squares = (planes @ channels).astype(np.uint8).tobytes()
                    missing.append((key, squares))
                    boards[key] = squares
                if missing:
                    with db:
                        db.executemany("INSERT OR IGNORE INTO boards VALUES (?, ?)", missing)
                result[start:start + len(batch)] = np.frombuffer(
                    b"".join(boards[key] for key in batch), dtype=np.uint8
                ).reshape(-1, 64)
        return torch.from_numpy(result)
