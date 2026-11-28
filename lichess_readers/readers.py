"""Proste czytniki strumieniowe formatów publikowanych przez Lichess."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import urlparse

import chess
import chess.pgn

from .lichess_io import open_text
from .models import EngineAnalysis, Game, Position, PrincipalVariation, Puzzle, Score


T = TypeVar("T")
Source = str | Path | io.TextIOBase


def _limited(items: Iterator[T], limit: int | None) -> Iterator[T]:
    if limit is not None and limit < 0:
        raise ValueError("limit nie może być ujemny")
    yield from items if limit is None else islice(items, limit)


def _complete_fen(fen: str) -> str:
    fields = fen.split()
    if len(fields) == 4:
        fields.extend(("0", "1"))
    if len(fields) != 6:
        raise ValueError("FEN musi mieć cztery albo sześć pól")
    completed = " ".join(fields)
    chess.Board(completed)
    return completed


def _score(data: dict[str, object]) -> Score:
    cp = data.get("cp")
    mate = data.get("mate")
    return Score(
        cp=int(cp) if cp is not None else None,
        mate=int(mate) if mate is not None else None,
    )


def iter_evaluations(
    source: Source,
    *,
    limit: int | None = None,
    strict: bool = True,
) -> Iterator[Position]:
    """Zwracaj pozycje z eksportu ``lichess_db_eval.jsonl.zst``.

    Każda pozycja zachowuje wszystkie analizy i warianty główne. Pola ``score``,
    ``move_uci`` oraz ``line_uci`` pochodzą z pierwszego wariantu najgłębszej
    analizy, zgodnie z zaleceniem Lichess.
    """

    def generate() -> Iterator[Position]:
        with open_text(source) as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    analyses = tuple(
                        EngineAnalysis(
                            depth=int(raw_analysis["depth"]),
                            knodes=int(raw_analysis["knodes"]),
                            variations=tuple(
                                PrincipalVariation(
                                    moves_uci=tuple(raw_pv.get("line", "").split()),
                                    score=_score(raw_pv),
                                )
                                for raw_pv in raw_analysis["pvs"]
                            ),
                        )
                        for raw_analysis in data["evals"]
                    )
                    candidates = [analysis for analysis in analyses if analysis.variations]
                    selected = max(
                        candidates,
                        key=lambda analysis: (analysis.depth, analysis.knodes),
                    )
                    best = selected.variations[0]
                    yield Position(
                        fen=_complete_fen(data["fen"]),
                        source="evaluation",
                        move_uci=best.moves_uci[0] if best.moves_uci else None,
                        move_kind="engine",
                        score=best.score,
                        score_pov="side_to_move",
                        line_uci=best.moves_uci,
                        analyses=analyses,
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    if strict:
                        raise ValueError(
                            f"Niepoprawna ewaluacja w wierszu {line_number}: {error}"
                        ) from error

    yield from _limited(generate(), limit)


def iter_puzzles(
    source: Source,
    *,
    limit: int | None = None,
    strict: bool = True,
) -> Iterator[Puzzle]:
    """Zwracaj puzzle z rozpakowanego ``.csv`` albo skompresowanego ``.csv.zst``."""

    def generate() -> Iterator[Puzzle]:
        with open_text(source, encoding="utf-8-sig") as stream:
            for line_number, row in enumerate(csv.DictReader(stream), start=2):
                try:
                    moves = tuple(row["Moves"].split())
                    if len(moves) < 2:
                        raise ValueError("Brakuje ruchu ustawiającego albo rozwiązania")
                    board = chess.Board(row["FEN"])
                    setup = chess.Move.from_uci(moves[0])
                    if setup not in board.legal_moves:
                        raise ValueError(f"Nielegalny ruch ustawiający: {moves[0]}")
                    board.push(setup)
                    puzzle_fen = board.fen()

                    # Sprawdzenie całej linii chroni przed błędnymi etykietami ruchów.
                    for move_uci in moves[1:]:
                        move = chess.Move.from_uci(move_uci)
                        if move not in board.legal_moves:
                            raise ValueError(f"Nielegalny ruch rozwiązania: {move_uci}")
                        board.push(move)

                    daily = (row.get("DailyDate") or "").strip()
                    yield Puzzle(
                        puzzle_id=row["PuzzleId"],
                        source_fen=row["FEN"],
                        fen=puzzle_fen,
                        setup_move_uci=moves[0],
                        solution_uci=moves[1:],
                        rating=int(row["Rating"]),
                        rating_deviation=int(row["RatingDeviation"]),
                        popularity=int(row["Popularity"]),
                        plays=int(row["NbPlays"]),
                        themes=tuple((row.get("Themes") or "").split()),
                        game_url=row.get("GameUrl") or "",
                        opening_tags=tuple((row.get("OpeningTags") or "").split()),
                        daily_timestamp_ms=int(daily) if daily else None,
                    )
                except (KeyError, TypeError, ValueError) as error:
                    if strict:
                        raise ValueError(
                            f"Niepoprawny puzzle w wierszu CSV {line_number}: {error}"
                        ) from error

    yield from _limited(generate(), limit)


def _game_id(site: str) -> str | None:
    path = urlparse(site).path.strip("/")
    return path.split("/", 1)[0] if path else None


def _game_from_pgn(game: chess.pgn.Game) -> Game:
    game_id = _game_id(game.headers.get("Site", ""))
    result = game.headers.get("Result")
    board = game.board()
    node: chess.pgn.GameNode = game
    positions: list[Position] = []
    ply = 0

    while True:
        next_node = node.next()
        move = next_node.move if next_node is not None else None
        evaluation = node.eval()
        score = None
        if evaluation is not None:
            white_score = evaluation.white()
            mate = white_score.mate()
            cp = white_score.score()
            if mate is not None:
                score = Score(mate=mate)
            elif cp is not None:
                score = Score(cp=cp)

        positions.append(
            Position(
                fen=board.fen(),
                source="game",
                move_uci=move.uci() if move is not None else None,
                move_kind="played" if move is not None else None,
                score=score,
                score_pov="white" if score is not None else None,
                game_id=game_id,
                ply=ply,
                result=result,
                move_san=board.san(move) if move is not None else None,
                clock_seconds=node.clock(),
            )
        )
        if next_node is None:
            break
        board.push(move)
        node = next_node
        ply += 1

    return Game(game_id=game_id, headers=dict(game.headers), positions=tuple(positions))


def iter_games(
    source: Source,
    *,
    limit: int | None = None,
    strict: bool = True,
) -> Iterator[Game]:
    """Zwracaj partie z pliku PGN, PGN.ZST lub strumienia tekstowego."""

    def generate() -> Iterator[Game]:
        with open_text(source) as stream:
            game_number = 0
            while True:
                try:
                    game = chess.pgn.read_game(stream)
                except (ValueError, UnicodeError) as error:
                    if strict:
                        raise ValueError(
                            f"Niepoprawny PGN w pobliżu partii {game_number + 1}: {error}"
                        ) from error
                    continue
                if game is None:
                    return
                game_number += 1
                if game.errors:
                    if strict:
                        raise ValueError(f"Niepoprawna partia {game_number}: {game.errors[0]}")
                    continue
                variant = game.headers.get("Variant", "Standard").lower()
                if variant in {"standard", "from position"}:
                    yield _game_from_pgn(game)

    yield from _limited(generate(), limit)


def iter_positions(
    source: Source,
    kind: Literal["evaluation", "puzzle", "game"],
    *,
    limit: int | None = None,
    strict: bool = True,
    include_terminal: bool = False,
) -> Iterator[Position]:
    """Zwracaj wspólny model ``Position`` niezależnie od formatu źródła."""

    if kind == "evaluation":
        positions: Iterator[Position] = iter_evaluations(source, strict=strict)
    elif kind == "puzzle":
        positions = (puzzle.position() for puzzle in iter_puzzles(source, strict=strict))
    elif kind == "game":
        positions = (
            position
            for game in iter_games(source, strict=strict)
            for position in game.positions
            if include_terminal or position.move_uci is not None
        )
    else:
        raise ValueError(f"Nieobsługiwany rodzaj danych: {kind}")
    yield from _limited(positions, limit)


def load_evaluations(source: Source, *, limit: int | None = None) -> list[Position]:
    """Wczytaj ewaluacje do pamięci."""

    return list(iter_evaluations(source, limit=limit))


def load_puzzles(source: Source, *, limit: int | None = None) -> list[Puzzle]:
    """Wczytaj puzzle do pamięci."""

    return list(iter_puzzles(source, limit=limit))


def load_games(source: Source, *, limit: int | None = None) -> list[Game]:
    """Wczytaj partie do pamięci."""

    return list(iter_games(source, limit=limit))


def load_positions(
    source: Source,
    kind: Literal["evaluation", "puzzle", "game"],
    *,
    limit: int | None = None,
) -> list[Position]:
    """Wczytaj znormalizowane pozycje do pamięci."""

    return list(iter_positions(source, kind, limit=limit))
