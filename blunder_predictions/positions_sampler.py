"""Szybkie próbkowanie partii Lichess z chronologicznym podziałem ruchów.

Budowa: ``python -m blunder_predictions.positions_sampler --output data/rapid``.
Odczyt: ``load_samples('data/rapid', split='train')`` albo
``group_by_player('data/rapid')``. Pliki JSONL można też czytać strumieniowo
przez ``iter_samples``; ``read_manifest`` zwraca parametry i liczebności.
Pełne wybrane partie są zapisywane w ``games.pgn``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Callable, Iterator, Literal, Mapping
from lichess_readers import Game, Position, iter_games, open_text
from paths_config import LICHESS_GAMES_2026_10_PATH


Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
Progress = Callable[[str, int], None]
_COMMENT = re.compile(r"\{[^}]*\}")
_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


@dataclass(frozen=True)
class SamplingConfig:
    """Parametry wyboru graczy i liczby ich ruchów w każdym zbiorze.

    Daty graniczne są włączne. Domyślnie: 1–21, 22–26 i 27–31 października.
    Każdy wybrany gracz musi mieć odpowiednio 300, 100 i 100 ruchów.
    ``candidate_pool`` określa ilu najlepszych kandydatów sprawdzić dokładnie.
    """

    source: str | Path = LICHESS_GAMES_2026_10_PATH
    speed: str = "Rapid"
    min_elo: int = 1000
    max_elo: int = 1500
    target_players: int = 100
    train_moves: int = 300
    validation_moves: int = 100
    test_moves: int = 100
    train_end: date = date(2026, 10, 21)
    validation_end: date = date(2026, 10, 26)
    candidate_pool: int = 1000
    max_games: int | None = None
    strict_pgn: bool = True

    def __post_init__(self) -> None:
        if self.min_elo > self.max_elo:
            raise ValueError("min_elo musi być mniejsze lub równe max_elo")
        if self.target_players <= 0 or min(self.quotas.values()) <= 0:
            raise ValueError("Liczba graczy i liczby ruchów muszą być dodatnie")
        if self.candidate_pool < self.target_players:
            raise ValueError("candidate_pool musi być co najmniej target_players")
        if self.train_end >= self.validation_end:
            raise ValueError("train_end musi być wcześniejsza niż validation_end")
        if self.max_games is not None and self.max_games <= 0:
            raise ValueError("max_games musi być dodatnie")

    @property
    def quotas(self) -> dict[Split, int]:
        return {
            "train": self.train_moves,
            "validation": self.validation_moves,
            "test": self.test_moves,
        }


@dataclass(frozen=True)
class MoveSample:
    """Pozycja przed ruchem wybranego gracza i ruch faktycznie zagrany."""

    split: Split
    player_id: str
    player: str
    player_elo: int
    color: Literal["white", "black"]
    opponent: str
    opponent_elo: int | None
    speed: str
    time_control: str
    played_at_utc: str
    game_id: str | None
    result: str
    ply: int
    fen: str
    move_uci: str
    move_san: str | None
    clock_seconds: float | None


@dataclass(frozen=True)
class PreMoveClockSample(MoveSample):
    """Sample whose clock_seconds is already measured BEFORE the move."""


@dataclass(frozen=True)
class _Player:
    player_id: str
    name: str
    elo: int
    color: Literal["white", "black"]
    opponent: str
    opponent_elo: int | None


@dataclass(frozen=True)
class _RawGame:
    number: int
    headers: dict[str, str]
    white_moves: int
    black_moves: int
    pgn: str | None


def _rating(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _game_date(headers: Mapping[str, str]) -> date | None:
    raw = headers.get("UTCDate") or headers.get("Date", "")
    try:
        return date.fromisoformat(raw.replace(".", "-"))
    except ValueError:
        return None


def _split(day: date, config: SamplingConfig) -> Split:
    if day <= config.train_end:
        return "train"
    if day <= config.validation_end:
        return "validation"
    return "test"


def _players(headers: Mapping[str, str], config: SamplingConfig) -> dict[str, _Player]:
    result: dict[str, _Player] = {}
    for color, other in (("white", "black"), ("black", "white")):
        name = headers.get(color.title(), "").strip()
        elo = _rating(headers.get(f"{color.title()}Elo"))
        if not name or elo is None or not config.min_elo <= elo <= config.max_elo:
            continue
        result[color] = _Player(
            player_id=name.casefold(),
            name=name,
            elo=elo,
            color=color,
            opponent=headers.get(other.title(), ""),
            opponent_elo=_rating(headers.get(f"{other.title()}Elo")),
        )
    return result


def _eligible_headers(
    headers: Mapping[str, str], config: SamplingConfig
) -> tuple[Split, dict[str, _Player]] | None:
    speed = config.speed.casefold()
    event = headers.get("Event", "").casefold()
    if not (event.startswith(f"rated {speed} ") or event.startswith(f"{speed} swiss ")):
        return None
    if headers.get("Variant", "Standard").casefold() != "standard":
        return None
    day = _game_date(headers)
    if day is None:
        return None
    players = _players(headers, config)
    return (_split(day, config), players) if players else None


def _position_color(position: Position) -> str:
    # Ply 0 to ruch białych; po każdym półruchu kolor się zmienia.
    return "white" if position.ply is not None and position.ply % 2 == 0 else "black"


def _count_san_tokens(line: str) -> int:
    """Policz półruchy bez tworzenia planszy; eksport Lichess nie ma wariantów."""
    count = 0
    for token in _COMMENT.sub(" ", line).split():
        if token in _RESULTS or token.startswith("$"):
            continue
        if token[0].isdigit() and "." in token:
            token = token.rsplit(".", 1)[-1]
            if not token:
                continue
        if token not in _RESULTS and not token.startswith(("(", ")", ";")):
            count += 1
    return count


def _scan_pgn(
    source: str | Path,
    accept: Callable[[dict[str, str]], bool],
    *,
    capture_pgn: bool,
    count_moves: bool,
    max_games: int | None,
    stage: str,
    progress: Progress | None,
) -> Iterator[_RawGame]:
    """Czytaj nagłówki i ruchy jako tekst; pomijaj parsowanie niepasujących partii.

    Eksport Lichess rozdziela nagłówki i ruchy pustą linią, a partie kolejną.
    """
    if progress:
        progress(stage, 0)
    with open_text(source) as stream:
        game_number = 0
        while True:
            headers: dict[str, str] = {}
            header_lines: list[str] = []
            for line in stream:
                if not line.strip():
                    if header_lines:
                        break
                    continue
                if line.startswith("["):
                    header_lines.append(line.rstrip("\r\n") + "\n")
                    key, _, value = line[1:].partition(" ")
                    value = value.rstrip("\r\n")
                    if value.startswith('"') and value.endswith('"]'):
                        headers[key] = value[1:-2]
            if not header_lines:
                return

            selected = accept(headers)
            pgn_lines = header_lines + ["\n"] if selected and capture_pgn else None
            plies = 0
            for line in stream:
                if not line.strip():
                    break
                if selected:
                    if count_moves:
                        plies += _count_san_tokens(line)
                    if pgn_lines is not None:
                        pgn_lines.append(line.rstrip("\r\n") + "\n")
            game_number += 1
            if selected:
                yield _RawGame(
                    number=game_number, headers=headers,
                    white_moves=(plies + 1) // 2,
                    black_moves=plies // 2,
                    pgn="".join(pgn_lines) + "\n" if pgn_lines is not None else None,
                )
            if progress and game_number % 100_000 == 0:
                progress(stage, game_number)
            if max_games is not None and game_number >= max_games:
                return


def _find_candidates(config: SamplingConfig, progress: Progress | None) -> list[str]:
    """Pierwszy przebieg: licz ruchy tekstowo i wybierz obiecujących graczy."""
    counts: dict[str, list[int]] = {}
    for raw in _scan_pgn(
        config.source, lambda h: _eligible_headers(h, config) is not None,
        capture_pgn=False, count_moves=True, max_games=config.max_games,
        stage="scan", progress=progress,
    ):
        matched = _eligible_headers(raw.headers, config)
        assert matched is not None
        split, players = matched
        index = SPLITS.index(split)
        for color, player in players.items():
            moves = raw.white_moves if color == "white" else raw.black_moves
            if moves:
                totals = counts.setdefault(player.player_id, [0, 0, 0])
                totals[index] += moves

    quotas = tuple(config.quotas.values())
    eligible = [
        (sum(totals), player_id)
        for player_id, totals in counts.items()
        if all(totals[index] >= quotas[index] for index in range(3))
    ]
    eligible.sort(key=lambda item: (-item[0], item[1]))
    if len(eligible) < config.target_players:
        raise ValueError(
            f"Znaleziono tylko {len(eligible)} graczy spełniających progi; "
            f"wymagano {config.target_players}. Zmniejsz progi lub rozszerz daty."
        )
    return [player_id for _, player_id in eligible[:config.candidate_pool]]


def _played_at(headers: Mapping[str, str]) -> str:
    day = _game_date(headers)
    assert day is not None
    try:
        clock_time = time.fromisoformat(headers.get("UTCTime", "00:00:00"))
    except ValueError:
        clock_time = time(0, 0)
    return datetime.combine(day, clock_time, timezone.utc).isoformat().replace("+00:00", "Z")


def _collect_samples(
    config: SamplingConfig, candidates: list[str], progress: Progress | None
) -> tuple[list[str], dict[Split, list[MoveSample]], list[str]]:
    """Drugi przebieg: parsuj tylko partie kandydatów do wypełnienia kwot."""
    candidate_set = set(candidates)
    remaining = {player: dict(config.quotas) for player in candidates}
    by_player: dict[str, dict[Split, list[MoveSample]]] = {
        player: {split: [] for split in SPLITS} for player in candidates
    }
    game_numbers: dict[str, set[int]] = defaultdict(set)
    saved_games: dict[int, tuple[str, str]] = {}
    complete: set[str] = set()

    def accept(headers: dict[str, str]) -> bool:
        matched = _eligible_headers(headers, config)
        if matched is None:
            return False
        split, players = matched
        return any(
            player.player_id in candidate_set and remaining[player.player_id][split] > 0
            for player in players.values()
        )

    for raw in _scan_pgn(
        config.source, accept, capture_pgn=True, count_moves=False,
        max_games=config.max_games, stage="collect", progress=progress,
    ):
        assert raw.pgn is not None
        game = next(iter_games(io.StringIO(raw.pgn), limit=1, strict=config.strict_pgn), None)
        if game is None:
            continue
        matched = _eligible_headers(game.headers, config)
        if matched is None:
            continue
        split, players = matched
        active = {
            color: player for color, player in players.items()
            if player.player_id in candidate_set and remaining[player.player_id][split] > 0
        }
        timestamp = _played_at(game.headers)
        captured = False
        for position in game.positions:
            if position.move_uci is None:
                continue
            player = active.get(_position_color(position))
            if player is None or remaining[player.player_id][split] == 0:
                continue
            if position.move_uci is None or position.ply is None:
                continue
            by_player[player.player_id][split].append(MoveSample(
                split=split, player_id=player.player_id, player=player.name,
                player_elo=player.elo, color=player.color,
                opponent=player.opponent, opponent_elo=player.opponent_elo,
                speed=config.speed.lower(),
                time_control=game.headers.get("TimeControl", ""),
                played_at_utc=timestamp, game_id=game.game_id,
                result=game.headers.get("Result", ""), ply=position.ply,
                fen=position.fen, move_uci=position.move_uci,
                move_san=position.move_san, clock_seconds=position.clock_seconds,
            ))
            remaining[player.player_id][split] -= 1
            game_numbers[player.player_id].add(raw.number)
            captured = True
        if captured:
            saved_games[raw.number] = (timestamp, raw.pgn)
            for player in active.values():
                if all(value == 0 for value in remaining[player.player_id].values()):
                    complete.add(player.player_id)
        if len(complete) >= config.target_players:
            break

    if len(complete) < config.target_players:
        raise ValueError(
            f"Po parsowaniu partii tylko {len(complete)} graczy ma wszystkie ruchy; "
            f"wymagano {config.target_players}. Zwiększ candidate_pool."
        )
    selected = [player for player in candidates if player in complete][:config.target_players]
    samples: dict[Split, list[MoveSample]] = {split: [] for split in SPLITS}
    for player in selected:
        for split in SPLITS:
            samples[split].extend(by_player[player][split])
    for split in SPLITS:
        samples[split].sort(key=lambda row: (row.played_at_utc, row.game_id or "", row.ply))

    selected_games = set().union(*(game_numbers[player] for player in selected))
    pgns = [saved_games[number][1] for number in
            sorted(selected_games, key=lambda number: (saved_games[number][0], number))]
    return selected, samples, pgns


def build_dataset(
    output_dir: str | Path,
    config: SamplingConfig | None = None,
    *,
    progress: Progress | None = None,
) -> dict:
    """Zapisz ruchy w JSONL, pełne partie w PGN i parametry w manifest.json.

    Pierwszy przebieg liczy ruchy bez parsowania szachów. Drugi parsuje tylko
    partie kandydatów i może skończyć przed końcem archiwum.
    """
    config = config or SamplingConfig()
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Katalog wyjściowy nie jest pusty: {output}")
    if not Path(config.source).is_file():
        raise FileNotFoundError(config.source)
    output.mkdir(parents=True, exist_ok=True)

    candidates = _find_candidates(config, progress)
    players, samples, pgns = _collect_samples(config, candidates, progress)
    manifest = {
        "version": 2,
        "source": str(config.source),
        "speed": config.speed.lower(),
        "elo_range": [config.min_elo, config.max_elo],
        "train_end": config.train_end.isoformat(),
        "validation_end": config.validation_end.isoformat(),
        "players": players,
        "moves_per_player": config.quotas,
        "rows": {split: len(samples[split]) for split in SPLITS},
        "games": len(pgns),
    }
    for split in SPLITS:
        path = output / f"{split}.jsonl"
        temporary_path = output / f"{split}.jsonl.tmp"
        with temporary_path.open("w", encoding="utf-8") as stream:
            for sample in samples[split]:
                stream.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
        os.replace(temporary_path, path)
    temporary_games = output / "games.pgn.tmp"
    with temporary_games.open("w", encoding="utf-8") as stream:
        stream.writelines(pgns)
    os.replace(temporary_games, output / "games.pgn")
    temporary_manifest = output / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_manifest, output / "manifest.json")
    return manifest


def read_manifest(dataset_dir: str | Path) -> dict:
    """Wczytaj parametry i liczebności zapisanego zbioru."""
    return json.loads((Path(dataset_dir) / "manifest.json").read_text(encoding="utf-8"))


def iter_sampled_games(dataset_dir: str | Path) -> Iterator[Game]:
    """Czytaj strumieniowo pełne partie zapisane w ``games.pgn``."""
    yield from iter_games(Path(dataset_dir) / "games.pgn")


def load_sampled_games(dataset_dir: str | Path) -> list[Game]:
    """Wczytaj wszystkie wybrane partie do listy."""
    return list(iter_sampled_games(dataset_dir))


def iter_samples(
    dataset_dir: str | Path,
    *,
    split: Split | None = None,
    player: str | None = None,
) -> Iterator[MoveSample]:
    """Czytaj leniwie jeden zbiór lub wszystkie; opcjonalnie filtruj gracza."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"Nieznany zbiór: {split}")
    player_id = player.casefold() if player is not None else None
    manifest_path = Path(dataset_dir) / "manifest.json"
    before_move = (read_manifest(dataset_dir).get("clock_seconds") == "before_move"
                   if manifest_path.is_file() else False)
    sample_class = PreMoveClockSample if before_move else MoveSample
    for name in (split,) if split is not None else SPLITS:
        with (Path(dataset_dir) / f"{name}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                sample = sample_class(**json.loads(line))
                if player_id is None or sample.player_id == player_id:
                    yield sample


def load_samples(
    dataset_dir: str | Path,
    *,
    split: Split | None = None,
    player: str | None = None,
) -> list[MoveSample]:
    """Wczytaj wyniki ``iter_samples`` do listy."""
    return list(iter_samples(dataset_dir, split=split, player=player))


def group_by_player(
    dataset_dir: str | Path, *, split: Split | None = None
) -> dict[str, list[MoveSample]]:
    """Wczytaj ruchy jako słownik ``player_id -> ruchy``."""
    groups: dict[str, list[MoveSample]] = defaultdict(list)
    for sample in iter_samples(dataset_dir, split=split):
        groups[sample.player_id].append(sample)
    return dict(groups)


from uuid import uuid4
def main() -> None:
    default_output_path = Path(__file__).parent / "position_samples" / "enriched-10112026" 
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output_path, help="Pusty katalog na dataset")
    parser.add_argument("--source", type=Path, default=Path(LICHESS_GAMES_2026_10_PATH))
    parser.add_argument("--speed", default="Rapid")
    parser.add_argument("--min-elo", type=int, default=1000)
    parser.add_argument("--max-elo", type=int, default=1500)
    parser.add_argument("--players", type=int, default=100)
    parser.add_argument("--candidate-pool", type=int, default=1000)
    parser.add_argument("--train-moves", type=int, default=300)
    parser.add_argument("--validation-moves", type=int, default=100)
    parser.add_argument("--test-moves", type=int, default=100)
    parser.add_argument("--train-end", type=date.fromisoformat, default=date(2026, 10, 21))
    parser.add_argument("--validation-end", type=date.fromisoformat, default=date(2026, 10, 26))
    parser.add_argument("--max-games", type=int, help="Limit partii do szybkiej próby")
    args = parser.parse_args()
    config = SamplingConfig(
        source=args.source, speed=args.speed, min_elo=args.min_elo,
        max_elo=args.max_elo, target_players=args.players,
        candidate_pool=args.candidate_pool,
        train_moves=args.train_moves, validation_moves=args.validation_moves,
        test_moves=args.test_moves, train_end=args.train_end,
        validation_end=args.validation_end, max_games=args.max_games,
    )
    manifest = build_dataset(
        args.output, config,
        progress=lambda stage, count: print(f"{stage}: {count:,} sprawdzonych partii", flush=True),
    )
    print(json.dumps(manifest["rows"], ensure_ascii=False))
    print(f"Zapisano w {args.output}")


if __name__ == "__main__":
    main()
