"""Sprawdza, ile puzzli Lichess MAIA3 rozwiązuje przy różnych Elo."""

import argparse
from collections import deque
from itertools import batched
from pathlib import Path
from typing import NamedTuple

import chess
import torch

from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.model_registry import resolve_checkpoint_path
from maia3.uci import load_model, parse_args
from maia3.utils import get_all_possible_moves, mirror_move

from paths_config import LICHESS_PUZZLE_CSV_PATH
from lichess_readers import iter_puzzles


ELOS = (1000,2000,2500)
PUZZLE_LIMIT = 10_000
BATCH_SIZE = 1000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

all_moves = get_all_possible_moves()
move_to_idx = {move: index for index, move in enumerate(all_moves)}


class PuzzleSample(NamedTuple):
    board: chess.Board
    solution_uci: tuple[str, ...]
    history: deque[torch.Tensor]
    token: torch.Tensor


def get_model(model_name: str, device: str):
    """Ładuje model MAIA3 na device i zwraca go w trybie ewaluacji."""
    cfg = parse_args(["--model", model_name, "--device", device])
    cfg.checkpoint_path = resolve_checkpoint_path(cfg.model_spec)
    return load_model(cfg).eval()


def iter_puzzle_samples(model, source: Path, limit: int):
    """Zwraca kolejno pozycję, linię rozwiązania, historię i token MAIA3."""
    for puzzle in iter_puzzles(source, limit=limit):
        board = chess.Board(puzzle.fen)
        history = deque(maxlen=model.cfg.history)
        history.append(tokenize_board(chess.Board(puzzle.source_fen)))
        history.append(tokenize_board(board))
        token = get_historical_tokens(
            history, model.cfg, base=0.0, inc=0.0,
            clk_left_before=0.0, clk_ponder=0.0,
        )
        yield PuzzleSample(board, puzzle.solution_uci, history, token)


def predict_moves(model, samples: list[PuzzleSample], elo: int) -> list[str]:
    """Zwraca najlepszy legalny ruch modelu dla każdej pozycji w partii."""
    tokens = torch.stack([sample.token for sample in samples]).to(DEVICE)
    masks = torch.stack([
        get_legal_moves_mask(sample.board, move_to_idx) for sample in samples
    ]).to(DEVICE)
    elo_tensor = torch.full((len(samples),), elo, dtype=torch.long, device=DEVICE)

    with torch.inference_mode():
        logits_moves, _, _ = model(tokens, elo_tensor, elo_tensor)
        best_indices = logits_moves.masked_fill(~masks, float("-inf")).argmax(dim=-1)

    return [
        mirror_move(all_moves[index]) if sample.board.turn == chess.BLACK
        else all_moves[index]
        for index, sample in zip(best_indices.tolist(), samples)
    ]


def count_solved_puzzles(model, batch: tuple[PuzzleSample, ...], elo: int) -> int:
    """Liczy puzzle, dla których model wybiera wszystkie ruchy gracza z rozwiązania."""
    active = [
        PuzzleSample(sample.board.copy(stack=False), sample.solution_uci,
                     sample.history.copy(), sample.token)
        for sample in batch
    ]
    solved = 0
    move_index = 0

    while active:
        predicted_moves = predict_moves(model, active, elo)
        next_active = []
        for sample, move in zip(active, predicted_moves):
            if move != sample.solution_uci[move_index]:
                continue
            if move_index + 2 >= len(sample.solution_uci):
                solved += 1
                continue

            # Ruch gracza jest poprawny. Odtwórz odpowiedź przeciwnika z Lichess.
            sample.board.push_uci(move)
            sample.history.append(tokenize_board(sample.board))
            sample.board.push_uci(sample.solution_uci[move_index + 1])
            sample.history.append(tokenize_board(sample.board))
            token = get_historical_tokens(
                sample.history, model.cfg, base=0.0, inc=0.0,
                clk_left_before=0.0, clk_ponder=0.0,
            )
            next_active.append(PuzzleSample(sample.board, sample.solution_uci,
                                            sample.history, token))

        active = next_active
        move_index += 2
    return solved


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LICHESS_PUZZLE_CSV_PATH)
    parser.add_argument("--limit", type=int, default=PUZZLE_LIMIT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--model", default="maia3-79m")
    parser.add_argument("--elos", type=int, nargs="+", default=ELOS)
    args = parser.parse_args(argv)
    if args.limit < 0 or args.batch_size <= 0:
        parser.error("--limit musi być nieujemny, a --batch-size dodatni")
    if not args.source.is_file():
        parser.error(f"Brak pliku puzzli: {args.source}")

    model = get_model(args.model, DEVICE)
    elo_results = {elo: {"solved": 0, "unsolved": 0} for elo in args.elos}

    for batch_num, batch in enumerate(
        batched(iter_puzzle_samples(model, args.source, args.limit), args.batch_size)
    ):
        for elo in args.elos:
            solved = count_solved_puzzles(model, batch, elo)
            elo_results[elo]["solved"] += solved
            elo_results[elo]["unsolved"] += len(batch) - solved
        print(f">> BATCH_NUM {batch_num}: {elo_results}", flush=True)

    print(">> WYNIKI:")
    for elo in args.elos:
        solved = elo_results[elo]["solved"]
        total = solved + elo_results[elo]["unsolved"]
        percentage = solved / total if total else 0.0
        print(f"> DLA ELO {elo}: rozwiązane {solved}/{total} ({percentage:.2%})")


if __name__ == "__main__":
    main()
