"""Małe modele danych wspólne dla czytników Lichess."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

import chess


SourceKind = Literal["evaluation", "puzzle", "game"]
MoveKind = Literal["engine", "solution", "played"]


@dataclass(frozen=True, slots=True)
class Score:
    """Ocena pozycji w centypionach albo liczbie ruchów do mata."""

    cp: int | None = None
    mate: int | None = None

    def __post_init__(self) -> None:
        if (self.cp is None) == (self.mate is None):
            raise ValueError("Ocena musi zawierać dokładnie jedno z pól: cp albo mate")


@dataclass(frozen=True, slots=True)
class PrincipalVariation:
    """Jedna oceniona linia silnika zapisana jako ruchy UCI."""

    moves_uci: tuple[str, ...]
    score: Score


@dataclass(frozen=True, slots=True)
class EngineAnalysis:
    """Wynik jednego wyszukiwania silnika, opcjonalnie z wieloma liniami."""

    depth: int
    knodes: int
    variations: tuple[PrincipalVariation, ...]


@dataclass(frozen=True, slots=True)
class Position:
    """Bazowy model pozycji używany niezależnie od źródła danych."""

    fen: str
    source: SourceKind
    move_uci: str | None = None
    move_kind: MoveKind | None = None
    score: Score | None = None
    score_pov: Literal["white", "side_to_move"] | None = None
    line_uci: tuple[str, ...] = ()
    analyses: tuple[EngineAnalysis, ...] = ()
    themes: tuple[str, ...] = ()
    game_id: str | None = None
    ply: int | None = None
    result: str | None = None
    move_san: str | None = None
    clock_seconds: float | None = None

    def board(self) -> chess.Board:
        """Utwórz niezależną planszę ``python-chess``."""

        return chess.Board(self.fen)

    @property
    def best_move_uci(self) -> str | None:
        """Zwróć najlepszy ruch, jeśli źródło faktycznie go opisuje."""

        return self.move_uci if self.move_kind in {"engine", "solution"} else None


@dataclass(frozen=True, slots=True)
class Puzzle:
    """Jeden wiersz eksportu puzzli wraz z pozycją dla rozwiązującego."""

    puzzle_id: str
    source_fen: str
    fen: str
    setup_move_uci: str
    solution_uci: tuple[str, ...]
    rating: int
    rating_deviation: int
    popularity: int
    plays: int
    themes: tuple[str, ...]
    game_url: str
    opening_tags: tuple[str, ...] = ()
    daily_timestamp_ms: int | None = None

    def board(self) -> chess.Board:
        """Utwórz planszę pozycji pokazywanej rozwiązującemu."""

        return chess.Board(self.fen)

    def position(self) -> Position:
        """Zamień puzzle na wspólny model pozycji."""

        return Position(
            fen=self.fen,
            source="puzzle",
            move_uci=self.solution_uci[0],
            move_kind="solution",
            line_uci=self.solution_uci,
            themes=self.themes,
            game_id=self.puzzle_id,
        )


@dataclass(frozen=True, slots=True)
class Game:
    """Jedna partia PGN zamieniona na nagłówki i kolejne pozycje."""

    game_id: str | None
    headers: Mapping[str, str] = field(repr=False)
    positions: tuple[Position, ...] = field(repr=False)

