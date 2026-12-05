
from collections import deque
from copy import copy
from typing import Any

import chess
import torch
from torch import Tensor

from .positions_sampler import MoveSample, PreMoveClockSample
from .board_cache import BoardTokenCache
from .stockfish_helper import get_shared_engine
from maia3.dataset import get_historical_tokens, tokenize_board


class BlunderPredictorInput:
    def __init__(
        self, tokens: Tensor, player_elos: Tensor, opponent_elos: Tensor, labels: Tensor,
        player_ids: tuple[str, ...], plys: Tensor, time_controls: Tensor, clock_seconds: Tensor,
        player_indices: Tensor | None = None, *, history: int = 0, include_time_info: bool = False,
        token_times: Tensor | None = None,
    ):
        self.stored_tokens = tokens
        self.history = history
        self.include_time_info = include_time_info
        self.token_times = token_times
        self.player_elos = player_elos
        self.opponent_elos = opponent_elos
        self.labels = labels
        self.player_ids = player_ids
        self.plys = plys
        self.time_controls = time_controls
        self.clock_seconds = clock_seconds
        self.player_indices = player_indices
        self.feature_table: Tensor | None = None
        self.feature_rows: Tensor | None = None

    def __len__(self):
        return len(self.labels)

    def __setstate__(self, state):
        if "tokens" in state:  # Older dense dataclass instances.
            self.__init__(**state)
        else:
            self.__dict__.update(state)

    @property
    def tokens(self) -> Tensor:
        if not self.history:
            return self.stored_tokens
        return self.token_batch(slice(None), "cpu")

    def token_batch(self, indices, device) -> Tensor:
        squares = self.stored_tokens[indices].to(device)
        if not self.history:
            return squares
        planes = (squares.unsqueeze(-1) == torch.arange(1, 13, dtype=squares.dtype, device=device)).float()
        # The sampler supplies one board, so MAIA pads history with this board.
        planes = planes.repeat(1, 1, self.history)
        ponder = planes.new_zeros(len(squares), 1)
        if self.include_time_info:
            ponder = torch.cat((self.token_times[indices].to(device), ponder), dim=1)
        return torch.cat((planes, ponder.unsqueeze(1).expand(-1, 64, -1)), dim=-1)

    def with_features(self, table: Tensor, rows: Tensor) -> "BlunderPredictorInput":
        result = copy(self)
        result.feature_table, result.feature_rows = table, rows
        return result

    @classmethod
    def from_samples(
        cls, cfg: Any, move_samples: list[MoveSample], progress_label: str,
        *, board_cache: BoardTokenCache | None = None,
    ) -> "BlunderPredictorInput":
        if not move_samples:
            raise ValueError(f"Pusty zbiór: {progress_label}")
        sf = get_shared_engine()
        boards = board_cache.encode(move_samples) if board_cache is not None else None
        tokens, player_elos, opponent_elos, labels, player_ids, plys, times, clocks = [], [], [], [], [], [], [], []
        previous_clock: dict[tuple[str, str, str, str], float] = {}
        for idx, sample in enumerate(move_samples, 1):
            try:
                base, increment = (float(value) for value in sample.time_control.split("+", 1))
            except ValueError:
                base, increment = 0.0, 0.0
            if isinstance(sample, PreMoveClockSample):
                clock_before = sample.clock_seconds
            else:
                game_key = (sample.game_id or "", sample.played_at_utc, sample.player_id, sample.color)
                clock_before = previous_clock.get(game_key, base)
                if sample.clock_seconds is not None:
                    previous_clock[game_key] = sample.clock_seconds
            if boards is None:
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
            
            try:
                labels.append(sf.is_blunder(sample.fen, sample.move_uci))
            except (Exception, KeyboardInterrupt) as error:
                error.add_note(
                    f"{progress_label}, próbka {idx}/{len(move_samples)}, "
                    f"partia {sample.game_id}, FEN={sample.fen}, ruch={sample.move_uci}"
                )
                sf.save_cache()
                raise
            if sf.prepared_inputs % 10_000 == 0:
                sf.save_cache()
            if idx % 500 == 0:
                print(f">> {progress_label}: Przygotowano {idx} sampli", flush=True)
        include_time = getattr(cfg, "include_time_info", False)
        token_times = None
        if boards is not None and include_time:
            token_times = torch.tensor([(base / 100, inc / 100, clk / 100)
                                        for (base, inc), clk in zip(times, clocks)], dtype=torch.float32)
        return cls(
            tokens=boards if boards is not None else torch.stack(tokens),
            history=cfg.history if boards is not None else 0,
            include_time_info=include_time, token_times=token_times,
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
        result = copy(self)
        result.player_indices = indices
        return result
