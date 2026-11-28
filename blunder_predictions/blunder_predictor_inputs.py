
from collections import deque
from dataclasses import dataclass, replace
from typing import Any

import chess
import torch
from torch import Tensor

from .positions_sampler import MoveSample
from .stockfish_helper import get_shared_engine
from maia3.dataset import get_historical_tokens, tokenize_board


@dataclass(frozen=True)
class BlunderPredictorInput:
    tokens: Tensor
    player_elos: Tensor
    opponent_elos: Tensor
    labels: Tensor
    player_ids: tuple[str, ...]
    plys: Tensor
    time_controls: Tensor
    clock_seconds: Tensor
    player_indices: Tensor | None = None

    @classmethod
    def from_samples(
        cls, cfg: Any, move_samples: list[MoveSample], progress_label: str
    ) -> "BlunderPredictorInput":
        if not move_samples:
            raise ValueError(f"Pusty zbiór: {progress_label}")
        sf = get_shared_engine()
        tokens, player_elos, opponent_elos, labels, player_ids, plys, times, clocks = [], [], [], [], [], [], [], []
        previous_clock: dict[tuple[str, str, str, str], float] = {}
        for idx, sample in enumerate(move_samples, 1):
            try:
                base, increment = (float(value) for value in sample.time_control.split("+", 1))
            except ValueError:
                base, increment = 0.0, 0.0
            game_key = (sample.game_id or "", sample.played_at_utc, sample.player_id, sample.color)
            clock_before = previous_clock.get(game_key, base)
            if sample.clock_seconds is not None:
                previous_clock[game_key] = sample.clock_seconds
            history = deque([tokenize_board(chess.Board(sample.fen))], maxlen=cfg.history)
            tokens.append(get_historical_tokens(
                history, cfg, base=base, inc=increment,
                clk_left_before=clock_before, clk_ponder=0.0,
            ))
            player_elos.append(sample.player_elo)
            opponent_elos.append(sample.opponent_elo)
            player_ids.append(sample.player_id)
            plys.append(sample.ply)
            times.append((base, increment))
            clocks.append(clock_before)
            
            labels.append(sf.is_blunder(sample.fen, sample.move_uci))
            if sf.prepared_inputs % 10_000 == 0:
                sf.save_cache()
            if idx % 500 == 0:
                print(f">> {progress_label}: Przygotowano {idx} sampli", flush=True)
        return cls(
            tokens=torch.stack(tokens),
            player_elos=torch.tensor(player_elos),
            opponent_elos=torch.tensor(opponent_elos),
            labels=torch.tensor(labels, dtype=torch.float32),
            player_ids=tuple(player_ids),
            plys=torch.tensor(plys, dtype=torch.long),
            time_controls=torch.tensor(times, dtype=torch.float32),
            clock_seconds=torch.tensor(clocks, dtype=torch.float32),
        )

    def with_player_indices(self, player_to_idx: dict[str, int]) -> "BlunderPredictorInput":
        indices = torch.tensor(
            [player_to_idx.get(player_id, 0) for player_id in self.player_ids],
            dtype=torch.long,
        )
        return replace(self, player_indices=indices)
