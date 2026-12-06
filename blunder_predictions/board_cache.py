"""Compact board encoding used by the existing prepared-split cache."""

from pathlib import Path

import chess
import torch
from maia3.dataset import tokenize_board


class BoardTokenCache:
    def __init__(self, root):
        # Persistence is handled by prepare_splits (one atomic file per split).
        self.root = Path(root)

    def encode(self, samples):
        """Memoize repeated FENs within a split; 0=empty, 1..12=MAIA planes."""
        memo = {}
        result = torch.empty((len(samples), 64), dtype=torch.uint8)
        for index, sample in enumerate(samples):
            if sample.fen not in memo:
                dense = tokenize_board(chess.Board(sample.fen))
                packed = (dense.argmax(dim=-1) + 1).to(torch.uint8)
                packed[dense.sum(dim=-1) == 0] = 0
                memo[sample.fen] = packed
            result[index] = memo[sample.fen]
        return result
