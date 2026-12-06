"""Próbkowanie ruchów z miesięcznych partycji Lichess/standard-chess-games.

Daty UTC są włączne. Walidacja i test korzystają ze wspólnego okresu.
Ply oznacza liczbę wykonanych półruchów przed pozycją (pierwszy ruch ma ply=0).
Zegar w JSONL oznacza sekundy na zegarze gracza przed wykonaniem ruchu.
"""

from __future__ import annotations

import argparse
import hashlib
import fcntl
import io
import json
import math
import os
import random
import re
import shutil
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from itertools import accumulate, groupby, islice
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, Literal
from urllib.parse import urlsplit

import chess.pgn
import duckdb
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_url
import requests

from blunder_predictions.positions_sampler import (
    SPLITS, MoveSample, PreMoveClockSample, Progress, Split,
    _played_at, group_by_player, iter_sampled_games, iter_samples,
    load_sampled_games, load_samples, read_manifest,
)

REPO_ID = "Lichess/standard-chess-games"
DATA_ROOT = Path("/mnt/data/injectmyrepo/lichess_data")
GB = 1_000_000_000  # GB dziesiętne, nie GiB
DISK_LIMIT = 35 * GB
PARQUET_CACHE_LIMIT = 24 * GB
DUCKDB_SPILL_LIMIT = 4 * GB
DISK_HEADROOM = 1 * GB  # metadane FS, zaokrąglenia bloków itp.
_CHUNK_SIZE = 8 * 1024 * 1024
_WRITE_RESERVATION = 32 * 1024 * 1024
_INDEX_VERSION = 1  # zwiększ przy zmianie schematu lub filtrów indeksu
# Wyłącznie do planowania porcji odczytu. O przyjęciu gracza decydują rzeczywiste ruchy.
_ESTIMATED_MOVES_PER_GAME = 25
__all__ = [
    "MoveSample", "SamplingConfig", "build_dataset", "group_by_player", "iter_sampled_games",
    "iter_samples", "load_sampled_games", "load_samples", "main", "read_manifest",
]


@dataclass(frozen=True, kw_only=True)
class SamplingConfig:
    """Zakresy UTC i liczby ruchów jednej osoby. Oba końce każdego zakresu są włączne."""

    train_start: date = date(2026, 1, 1)
    train_end: date = date(2026, 5, 31)
    eval_start: date = date(2026, 6, 1)
    eval_end: date = date(2026, 7, 31)
    speed: str = "Rapid"
    min_elo: int = 1000
    max_elo: int = 1500
    target_players: int = 100
    train_moves: int = 300
    validation_moves: int = 100
    test_moves: int = 100
    mode: Literal["simple", "advanced"] = "simple"
    min_ply: int = 6
    min_clock_seconds: float = 10.0
    seed: int = 42
    revision: str = "main"
    threads: int = 8
    candidate_pool: int = 500
    max_files_per_month: int | None = None
    max_games_per_file: int | None = None

    def __post_init__(self) -> None:
        if not self.train_start <= self.train_end < self.eval_start <= self.eval_end:
            raise ValueError("Wymagane: train_start <= train_end < eval_start <= eval_end")
        if self.min_elo > self.max_elo or not self.speed.strip():
            raise ValueError("Sprawdź zakres Elo i nazwę tempa")
        if min(self.target_players, self.threads, self.candidate_pool, *self.quotas.values()) < 1:
            raise ValueError("Liczby graczy, ruchów, kandydatów i wątków muszą być dodatnie")
        if self.mode not in ("simple", "advanced") or self.min_ply < 0:
            raise ValueError("Niepoprawny tryb lub ujemny próg półruchu")
        if not math.isfinite(self.min_clock_seconds) or self.min_clock_seconds < 0:
            raise ValueError("Próg zegara musi być skończony i nieujemny")
        for limit in (self.max_files_per_month, self.max_games_per_file):
            if limit is not None and limit < 1:
                raise ValueError("Limity przeszukiwania muszą być dodatnie")

    @property
    def quotas(self) -> dict[Split, int]:
        return {"train": self.train_moves, "validation": self.validation_moves, "test": self.test_moves}

    @property
    def eval_moves(self) -> int:
        return self.validation_moves + self.test_moves


class DiskBudgetError(OSError):
    """Dalszy zapis przekroczyłby budżet; zachowane indeksy pozostają do wznowienia."""


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_size(path: Path) -> int:
    stat = path.lstat()
    # Liczymy większą z wielkości logicznej i faktycznej alokacji.
    return max(stat.st_size, getattr(stat, "st_blocks", 0) * 512)


def _tree_size(path: Path) -> int:
    total = 0
    for folder, dirs, files in os.walk(path, followlinks=False):
        # Nie podążaj za linkami do zasobów poza katalogiem.
        for name in dirs + files:
            try:
                total += _file_size(Path(folder) / name)
            except FileNotFoundError:
                pass
    return total


class _BudgetWriter(io.RawIOBase):
    """Plik binarny zgodny z PyArrow, kontrola miejsca przed kolejnymi zapisami."""

    def __init__(self, store, path: Path, *, cache=False, protect=()):
        super().__init__()
        self.store = store
        self.cache = cache
        self.protect = tuple(protect) + (path,)
        self.reserved = 0
        self.file = None
        self.file = path.open("xb", buffering=0)

    def writable(self):
        return True

    def tell(self):
        return self.file.tell()

    def write(self, data):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        data = memoryview(data).cast("B")
        size = len(data)
        if size > self.reserved:
            # Sprawdzamy katalog raz na porcję, a nie przy każdej linii JSONL.
            amount = max(size, _WRITE_RESERVATION)
            try:
                self.store.ensure_space(amount, cache=self.cache, protect=self.protect)
            except DiskBudgetError:
                self.store.ensure_space(size, cache=self.cache, protect=self.protect)
                amount = size
            self.reserved = amount
        written = 0
        while written < size:
            count = self.file.write(data[written:])
            if not count:
                raise OSError("Niepełny zapis na dysk")
            written += count
        self.reserved -= written
        return written

    def flush(self):
        if not self.closed and self.file is not None:
            self.file.flush()

    def close(self):
        if not self.closed:
            try:
                super().close()
            finally:
                if self.file is not None:
                    self.file.close()


def _retry_delay(headers, attempt: int, *, rate_limited=False) -> float:
    delays = []
    retry_after = headers.get("Retry-After", "")
    if retry_after:
        try:
            delays.append(float(retry_after))
        except ValueError:
            try:
                delays.append((parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
    # Hugging Face: RateLimit: "resolvers";r=0;t=219
    match = re.search(r"(?:^|[;,])\s*t\s*=\s*(\d+)", headers.get("RateLimit", ""))
    if match:
        delays.append(float(match.group(1)))
    return max([1.0, *delays]) + 1 if delays else (301 if rate_limited else min(300, 5 * 2 ** attempt))


class _DiskStore:
    def __init__(self, root: Path, token: str | bool):
        self.root = root
        self.private = root / ".sampler"
        self.cache = self.private / "parquet"
        self.index = self.private / "index"
        self.work = self.private / "work"
        for path in (self.cache, self.index, self.work):
            path.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                raise ValueError(f"Katalog roboczy nie może być linkiem symbolicznym: {path}")
        self.session = requests.Session()
        self.session.headers.update({"Accept-Encoding": "identity", "User-Agent": "lichess-sampler/1.0"})
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def ensure_space(self, additional=0, *, cache=False, protect=()):
        """Usuń wyłącznie własne, zamknięte pliki źródłowe (LRU)."""
        total = _tree_size(self.root)
        cached = _tree_size(self.cache)
        # Rezerwujemy cały limit spill, nawet jeśli DuckDB już zużył jego część.
        usable = DISK_LIMIT - DUCKDB_SPILL_LIMIT - DISK_HEADROOM
        protected = set(protect)

        def fits():
            return (total + additional <= usable
                    and cached + (additional if cache else 0) <= PARQUET_CACHE_LIMIT
                    and shutil.disk_usage(self.root).free >= additional + DISK_HEADROOM)

        if fits():
            return
        candidates = sorted((p for p in self.cache.glob("*.parquet")
                             if p.is_file() and not p.is_symlink() and p not in protected),
                            key=lambda p: p.stat().st_mtime_ns)
        for path in candidates:
            size = _file_size(path)
            path.unlink()
            total -= size
            cached -= size
            if fits():
                return
        raise DiskBudgetError(
            f"Brak miejsca w {self.root}: użyte {total / GB:.2f} GB, "
            f"potrzebne dodatkowo {additional / GB:.2f} GB; limit {DISK_LIMIT / GB:.0f} GB. "
            "Usuń niepotrzebne stare wyniki/indeksy lub zmniejsz zakres danych."
        )

    def writer(self, path: Path, *, cache=False, protect=()):
        return _BudgetWriter(self, path, cache=cache, protect=protect)

    def index_path(self, source: str, config: SamplingConfig) -> Path:
        # Każda rewizja jest już zawarta w source. Kwoty, seed i liczba graczy
        # nie zmieniają filtrów indeksu, więc nie unieważniają istniejących plików.
        filters = dict(version=_INDEX_VERSION, train_start=str(config.train_start),
                       train_end=str(config.train_end), eval_start=str(config.eval_start),
                       eval_end=str(config.eval_end), speed=config.speed.strip().lower(),
                       min_elo=config.min_elo, max_elo=config.max_elo,
                       max_games_per_file=config.max_games_per_file)
        key = _digest(json.dumps(filters, sort_keys=True))
        return self.index / key / (_digest(source) + ".parquet")

    def get_parquet(self, source: str) -> Path:
        path = self.cache / (_digest(source) + ".parquet")
        if path.is_file():
            os.utime(path, None)  # LRU: ostatnie użycie
            return path
        prefix = f"hf://datasets/{REPO_ID}@"
        if not source.startswith(prefix):
            raise ValueError(f"Niepoprawna ścieżka źródłowa: {source}")
        revision, filename = source[len(prefix):].split("/", 1)
        url = hf_hub_url(REPO_ID, filename, repo_type="dataset", revision=revision)
        partial = path.with_suffix(".part")
        for attempt in range(6):
            retry = None
            try:
                with self.session.get(url, stream=True, timeout=(30, 120)) as response:
                    if response.status_code in (429, 408, 500, 502, 503, 504):
                        if attempt == 5:
                            response.raise_for_status()
                        retry = _retry_delay(response.headers, attempt, rate_limited=response.status_code == 429)
                    else:
                        response.raise_for_status()
                        if response.status_code != 200:
                            raise OSError(f"Niepełna odpowiedź HTTP: {response.status_code}")
                        size = response.headers.get("Content-Length")
                        expected = int(size) if size and size.isdecimal() else None
                        if expected is not None:
                            self.ensure_space(expected, cache=True)
                        with self.writer(partial, cache=True) as stream:
                            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                                if chunk:
                                    stream.write(chunk)
                        if expected is not None and partial.stat().st_size != expected:
                            raise requests.exceptions.ChunkedEncodingError("Niepełny plik Parquet")
                        # Sprawdź, czy stopka i metadane Parquet są poprawne.
                        with partial.open("rb") as stream:
                            parquet = pq.ParquetFile(stream)
                            parquet.close()
                        partial.replace(path)
                        return path
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError):
                if attempt == 5:
                    raise
                retry = _retry_delay({}, attempt)
            finally:
                partial.unlink(missing_ok=True)
            if retry is not None:
                print(f"HF: ponowienie za {retry:.0f} s ({attempt + 1}/5): {filename}", flush=True)
                time.sleep(retry)
        raise RuntimeError(f"Nie udało się pobrać {filename}")


@contextmanager
def _locked_store(root: Path, token: str | bool):
    # Blokada dla wszystkich uruchomień tego samplera w tym katalogu (Linux).
    root.mkdir(parents=True, exist_ok=True)
    private = root / ".sampler"
    private.mkdir(exist_ok=True)
    if private.is_symlink():
        raise ValueError(f"Katalog roboczy nie może być linkiem symbolicznym: {private}")
    with (private / "run.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Inny sampler już korzysta z {root}") from exc
        store = _DiskStore(root, token)
        try:
            # Po SIGKILL pozostać mogą tylko własne pliki .part i katalog run-*.
            for folder in (store.cache, store.index):
                for partial in folder.rglob("*.part"):
                    partial.unlink(missing_ok=True)
            for old in store.work.glob("run-*"):
                if old.is_dir() and not old.is_symlink():
                    shutil.rmtree(old)
            store.ensure_space()
            yield store
        finally:
            store.session.close()
            fcntl.flock(lock, fcntl.LOCK_UN)


def _months(start: date, end: date) -> Iterator[str]:
    for index in range(start.year * 12 + start.month - 1, end.year * 12 + end.month):
        year, month = divmod(index, 12)
        yield f"data/year={year:04}/month={month + 1:02}"


def _source_files(config: SamplingConfig, token: str | bool = False) -> tuple[str, list[list[str]]]:
    months = sorted(set(_months(config.train_start, config.train_end))
                    | set(_months(config.eval_start, config.eval_end)))
    info = HfApi(token=token).dataset_info(REPO_ID, revision=config.revision, expand=["sha", "siblings"])
    if not info.sha or info.siblings is None:
        raise RuntimeError("Hugging Face nie zwrócił rewizji lub listy plików")
    by_month: dict[str, list[str]] = {month: [] for month in months}
    for item in info.siblings:
        folder, _, name = item.rfilename.rpartition("/")
        if folder in by_month and name.endswith(".parquet"):
            by_month[folder].append(f"hf://datasets/{REPO_ID}@{info.sha}/{item.rfilename}")
    missing = [month.removeprefix("data/year=").replace("/month=", "-")
               for month, files in by_month.items() if not files]
    if missing:
        raise ValueError(f"W {REPO_ID} (rewizja {info.sha}) brakuje danych za {', '.join(missing)}.")
    rng = random.Random(config.seed)
    partitions = []
    for files in by_month.values():
        files.sort()
        rng.shuffle(files)
        partitions.append(files[:config.max_files_per_month])
    return info.sha, partitions


def _index_files(db: duckdb.DuckDBPyConnection, store, paths: list[str], config: SamplingConfig) -> None:
    """Wczytaj trwałe indeksy; brakujący indeks zbuduj tylko raz dla danego pliku."""
    speed = config.speed.strip().lower()
    for path in paths:
        index = store.index_path(path, config)
        if not index.is_file():
            local = store.get_parquet(path)
            index.parent.mkdir(parents=True, exist_ok=True)
            partial = index.with_suffix(".part")
            try:
                # Zachowujemy oryginalny identyfikator HF zamiast lokalnej ścieżki.
                # Jest on używany także w hash() podczas losowania partii.
                reader = db.execute("""
                    SELECT CAST($source AS VARCHAR) AS path, file_row_number AS row_no,
                           UTCDate <= $train_end AS training,
                           CASE WHEN WhiteElo BETWEEN $lo AND $hi THEN nullif(lower(trim(White)), '') END AS w,
                           CASE WHEN BlackElo BETWEEN $lo AND $hi THEN nullif(lower(trim(Black)), '') END AS b
                    FROM read_parquet($local, file_row_number=true, hive_partitioning=false)
                    WHERE (UTCDate BETWEEN $train_start AND $train_end OR UTCDate BETWEEN $eval_start AND $eval_end)
                      AND (starts_with(lower(Event), $rated) OR starts_with(lower(Event), $swiss))
                      AND (WhiteElo BETWEEN $lo AND $hi OR BlackElo BETWEEN $lo AND $hi)
                      AND ($limit IS NULL OR file_row_number < $limit)
                """, dict(source=path, local=str(local), train_start=config.train_start,
                          train_end=config.train_end, eval_start=config.eval_start, eval_end=config.eval_end,
                          lo=config.min_elo, hi=config.max_elo, rated=f"rated {speed} ",
                          swiss=f"{speed} swiss ", limit=config.max_games_per_file)).fetch_record_batch(65536)
                with closing(reader), store.writer(partial, protect=(local,)) as stream:
                    with pq.ParquetWriter(stream, reader.schema, compression="zstd") as writer:
                        for batch in reader:
                            writer.write_batch(batch)
                partial.replace(index)
            finally:
                partial.unlink(missing_ok=True)
        db.execute("INSERT INTO games SELECT path, row_no, training, w, b FROM read_parquet(?)",
                   [str(index)])


def _rank_players(cursor: duckdb.DuckDBPyConnection, config: SamplingConfig, final: bool) -> None:
    # Liczba partii służy do wyboru kolejności sprawdzania. Po ostatnim pliku
    # sprawdzamy także graczy, którzy mogli wypełnić kwoty w kilku długich partiach.
    cursor.execute("""
        WITH appearances AS (
            SELECT unnest([w, b]) AS player, training FROM games
        ), totals AS (
            SELECT player, count_if(training) AS train_games, count_if(NOT training) AS eval_games
            FROM appearances WHERE player IS NOT NULL GROUP BY player
        )
        SELECT player FROM totals WHERE train_games >= ? AND eval_games >= ?
        ORDER BY least(train_games / ?, eval_games / ?) DESC, train_games + eval_games DESC, player
    """, [1 if final else math.ceil(config.train_moves / _ESTIMATED_MOVES_PER_GAME),
          1 if final else math.ceil(config.eval_moves / _ESTIMATED_MOVES_PER_GAME),
          config.train_moves, config.eval_moves])


def _pgn(row: dict) -> tuple[dict[str, str], str]:
    headers = {k: str(v) for k, v in row.items() if k != "movetext" and v is not None}
    headers["UTCDate"] = headers["UTCDate"].replace("-", ".")
    headers.setdefault("Date", headers["UTCDate"])
    lines = []
    for key, value in headers.items():
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'[{key} "{escaped}"]\n')
    return headers, "".join(lines) + "\n" + row["movetext"].strip() + "\n\n"


def _take_moves(
    row: dict, game_id: str, training: bool, active: dict[bool, str], quotas: dict[str, int],
    config: SamplingConfig, rng: random.Random,
) -> tuple[dict[str, list[PreMoveClockSample]], str]:
    """Sprawdź zegary całej linii głównej przed wylosowaniem półruchów."""
    headers, pgn = _pgn(row)
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.errors or game.headers.get("Variant", "Standard").lower() != "standard":
        return {}, pgn
    base = headers.get("TimeControl", "").partition("+")[0]
    initial = float(base) if base.isdecimal() else None
    clocks = {chess.WHITE: initial, chess.BLACK: initial}
    eligible = defaultdict(list)
    board = game.board()
    first_ply = board.ply()
    nodes = list(game.mainline())
    for offset, node in enumerate(nodes):
        color = board.turn if offset % 2 == 0 else not board.turn
        before, after = clocks[color], node.clock()
        clocks[color] = after  # Brak %clk przerywa historię tego koloru.
        if color not in active or before is None or after is None:
            continue
        if config.mode == "advanced" and (
            first_ply + offset < config.min_ply or before < config.min_clock_seconds
        ):
            continue
        eligible[color].append((offset, before))

    selected = {}
    for color, choices in eligible.items():
        count = quotas[active[color]]
        for offset, before in rng.sample(choices, min(count, len(choices))):
            selected[offset] = before
    if not selected:
        return {}, pgn
    samples = defaultdict(list)
    timestamp = _played_at(headers)
    for offset, node in enumerate(islice(nodes, max(selected) + 1)):
        if offset in selected:
            color = board.turn
            side, other = ("White", "Black") if color else ("Black", "White")
            player_id = active[color]
            samples[player_id].append(PreMoveClockSample(
                split="train" if training else "validation",
                player_id=player_id, player=headers[side], player_elo=int(headers[side + "Elo"]),
                color="white" if color else "black", opponent=headers.get(other, ""),
                opponent_elo=row.get(other + "Elo"), speed=config.speed.strip().lower(),
                time_control=headers.get("TimeControl", ""), played_at_utc=timestamp,
                game_id=game_id, result=headers.get("Result", ""), ply=board.ply(),
                fen=board.fen(), move_uci=node.move.uci(), move_san=board.san(node.move),
                clock_seconds=selected[offset],
            ))
        board.push(node.move)
    return samples, pgn


def _rows_for_players(store, path, refs, remaining, rng):
    """Czytaj movetext tylko z grup Parquet zawierających potrzebne wiersze."""
    refs = [(row_no, training, white, black) for row_no, training, white, black in refs
            if white in remaining[training] or black in remaining[training]]
    if not refs:
        return
    with store.get_parquet(path).open("rb") as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=True)
        sizes = [parquet.metadata.row_group(i).num_rows for i in range(parquet.num_row_groups)]
        ends = list(accumulate(sizes))
        # Sąsiednie grupy czytamy razem, by ograniczyć operacje lokalnego I/O.
        blocks = defaultdict(list)
        for row_no, training, white, black in refs:
            group = bisect_right(ends, row_no)
            local = row_no - (ends[group] - sizes[group])
            blocks[group // 16].append((group, local, training, white, black))
        order = list(blocks)
        rng.shuffle(order)
        for block in order:
            by_group = defaultdict(list)
            for group, local, training, white, black in blocks[block]:
                if remaining[training].get(white, 0) or remaining[training].get(black, 0):
                    by_group[group].append((local, training, white, black))
            if not by_group:
                continue
            groups = sorted(by_group)
            indices, players = [], []
            start = 0
            for group in groups:
                for local, training, white, black in by_group[group]:
                    indices.append(start + local)
                    players.append((training, white, black))
                start += sizes[group]
            rows = parquet.read_row_groups(groups).take(indices).to_pylist()
            for i in rng.sample(range(len(rows)), len(rows)):
                yield rows[i], *players[i]


@dataclass
class _PlayerSample:
    train: list[MoveSample]
    later: list[MoveSample]
    pgns: dict[str, tuple[str, str]]


def _draw_games(db, players, remaining, config):
    """Losuj kolejne partie każdego gracza z całego zindeksowanego okresu."""
    db.execute("""
        CREATE OR REPLACE TEMP TABLE draws AS
        WITH sides AS (
            SELECT *, unnest([w, b]) AS player FROM games
            WHERE w IN (FROM unnest($players)) OR b IN (FROM unnest($players))
        )
        SELECT *, row_number() OVER (
            PARTITION BY player, training ORDER BY hash($seed, path, row_no), path, row_no
        ) AS choice
        FROM sides WHERE player IN (FROM unnest($players))
    """, dict(players=players, seed=config.seed))
    # Wielkość pierwszej porcji jest szacunkiem kosztu. Każda następna sięga
    # po dalsze partie, również gdy poprzednie miały za mało adnotacji.
    train_step = math.ceil(config.train_moves / _ESTIMATED_MOVES_PER_GAME)
    eval_step = math.ceil(config.eval_moves / _ESTIMATED_MOVES_PER_GAME)
    start, stop = 0, 1
    while True:
        result = db.execute("""
            SELECT DISTINCT path, row_no, training, w, b FROM draws
            WHERE (training AND player IN (FROM unnest(?)) AND choice BETWEEN ? AND ?)
               OR (NOT training AND player IN (FROM unnest(?)) AND choice BETWEEN ? AND ?)
            ORDER BY path, row_no
        """, [list(remaining[True]), start * train_step + 1, stop * train_step,
              list(remaining[False]), start * eval_step + 1, stop * eval_step])
        batches = iter(lambda: result.fetchmany(8192), [])
        rows = (row for batch in batches for row in batch)
        found = False
        for path, refs in groupby(rows, key=itemgetter(0)):
            found = True
            yield path, (row[1:] for row in refs)
        if not found:
            return
        start, stop = stop, stop * 2


def _collect(db, store, players, config, needed):
    rng = random.Random(config.seed)
    samples = {player: _PlayerSample([], [], {}) for player in players}
    remaining = {True: dict.fromkeys(players, config.train_moves),
                 False: dict.fromkeys(players, config.eval_moves)}
    seen = set()
    complete = set()
    for path, refs in _draw_games(db, players, remaining, config):
        with closing(_rows_for_players(store, path, refs, remaining, rng)) as source_rows:
            for row, training, white, black in source_rows:
                quotas = remaining[training]
                active = {color: player for color, player in ((chess.WHITE, white), (chess.BLACK, black))
                          if player in quotas}
                if not active or not row.get("Site") or "[%clk" not in (row.get("movetext") or ""):
                    continue
                game_id = urlsplit(row["Site"]).path.strip("/").split("/", 1)[0]
                if not game_id or game_id in seen:
                    continue
                moves, pgn = _take_moves(row, game_id, training, active, quotas, config, rng)
                if moves:
                    seen.add(game_id)
                for player, rows in moves.items():
                    data = samples[player]
                    (data.train if training else data.later).extend(rows)
                    data.pgns[game_id] = (rows[0].played_at_utc, pgn)
                    quotas[player] -= len(rows)
                    if quotas[player] == 0:
                        del quotas[player]
                        if player not in remaining[not training]:
                            complete.add(player)
                if len(complete) >= needed:
                    break
        if len(complete) >= needed:
            break
    return {player: samples[player] for player in players if player in complete}


def _sample(db, store, partitions, config, progress):
    db.execute("CREATE TABLE games(path VARCHAR, row_no BIGINT, training BOOLEAN, w VARCHAR, b VARCHAR)")
    file_count, complete = 0, {}
    start, width = 0, 1
    last = max(map(len, partitions))
    while start < last:
        stop = min(last, start + width)
        # Po jednym pliku z każdego miesiąca, potem coraz większe porcje.
        batch = [files[i] for i in range(start, stop) for files in partitions if i < len(files)]
        _index_files(db, store, batch, config)
        file_count += len(batch)
        if progress:
            progress("Zindeksowane pliki Parquet", file_count)
        final = stop == last
        with db.cursor() as ranking:
            _rank_players(ranking, config, final)
            while ranked := ranking.fetchmany(config.candidate_pool):
                players = [p for (p,) in ranked if p not in complete]
                needed = config.target_players - len(complete)
                if players and (final or len(players) >= min(needed, config.candidate_pool)):
                    complete.update(_collect(db, store, players, config, needed))
                    if progress:
                        progress("Gracze z pełnymi kwotami", len(complete))
                if len(complete) >= config.target_players:
                    return dict(islice(complete.items(), config.target_players)), file_count
                if not final:
                    break
        start, width = stop, width * 2
    raise ValueError(f"Pełne kwoty uzyskano dla {len(complete)} z {config.target_players} wymaganych graczy. "
                     f"Sprawdzono {file_count} plików Parquet.")


def _write(output: Path, players, config, revision, file_count, store):
    samples: dict[Split, list[MoveSample]] = {split: [] for split in SPLITS}
    games = {}
    for player, data in players.items():
        random.Random(f"{config.seed}:{player}").shuffle(data.later)
        samples["train"].extend(data.train)
        samples["validation"].extend(data.later[:config.validation_moves])
        samples["test"].extend(replace(row, split="test") for row in data.later[config.validation_moves:])
        games.update(data.pgns)
    for split, rows in samples.items():
        rows.sort(key=lambda r: (r.played_at_utc.removesuffix("Z"), r.game_id, r.ply))
        with store.writer(output / f"{split}.jsonl") as stream:
            for row in rows:
                stream.write((json.dumps(vars(row), ensure_ascii=False) + "\n").encode("utf-8"))
    with store.writer(output / "games.pgn") as stream:
        for game_id in sorted(games, key=lambda k: (games[k][0].removesuffix("Z"), k)):
            stream.write(games[game_id][1].encode("utf-8"))
    manifest = {
        "version": 3, "source": REPO_ID, "revision": revision, "files_scanned": file_count,
        "mode": config.mode, "min_ply": config.min_ply, "min_clock_seconds": config.min_clock_seconds,
        "clock_seconds": "before_move", "speed": config.speed.strip().lower(),
        "elo_range": [config.min_elo, config.max_elo], "seed": config.seed,
        "train_start": config.train_start.isoformat(), "train_end": config.train_end.isoformat(),
        "eval_start": config.eval_start.isoformat(), "eval_end": config.eval_end.isoformat(),
        "candidate_pool": config.candidate_pool, "max_files_per_month": config.max_files_per_month,
        "max_games_per_file": config.max_games_per_file, "players": list(players),
        "moves_per_player": config.quotas, "rows": {s: len(rows) for s, rows in samples.items()},
        "games": len(games),
    }
    with store.writer(output / "manifest.json") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    return manifest


def build_dataset(output_dir: str | Path, config: SamplingConfig | None = None,
                  *, progress: Progress | None = None) -> dict:
    """Wszystkie dane robocze i wyniki pod DATA_ROOT; trwały cache między uruchomieniami."""
    config = config or SamplingConfig()
    root = DATA_ROOT.resolve()
    output = (root / Path(output_dir)).resolve()
    if not output.is_relative_to(root) or output == root or output.is_relative_to(root / ".sampler"):
        raise ValueError(f"Katalog wyjściowy musi być pod {root}, poza .sampler: {output}")
    # Token opcjonalny wyłącznie z już ustawionej zmiennej środowiskowej.
    # Nie wywołujemy login(), nie zapisujemy ani nie odczytujemy tokenu z dysku.
    token = os.environ.get("HF_TOKEN") or False
    with _locked_store(root, token) as store:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"Katalog wyjściowy nie jest pusty: {output}")
        revision, partitions = _source_files(config, token)
        if progress:
            progress("Pliki Parquet w zakresie wyszukiwania", sum(map(len, partitions)))
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=store.work, prefix="run-") as temporary:
            work = Path(temporary)
            spill = work / "spill"
            spill.mkdir()
            # Brak pliku DB i WAL: trwałe dane indeksu są w plikach Parquet.
            # DuckDB ma ograniczony osobny budżet na ewentualne spillowanie.
            with duckdb.connect(":memory:", config={
                "memory_limit": "48GB", "threads": config.threads,
                "preserve_insertion_order": False, "temp_directory": str(spill),
                "max_temp_directory_size": f"{DUCKDB_SPILL_LIMIT}B",
            }) as db:
                players, files = _sample(db, store, partitions, config, progress)
            ready = work / "dataset"
            ready.mkdir()
            manifest = _write(ready, players, config, revision, files, store)
            if output.is_dir():
                output.rmdir()
            ready.rename(output)  # jeden filesystem, bez drugiej kopii datasetu
        return manifest


def main(defaults: SamplingConfig | None = None, output: Path | None = None) -> None:
    defaults = defaults or SamplingConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output", type=Path, required=output is None, default=output, help=f"Katalog docelowy (względem {DATA_ROOT} lub absolutny wewnątrz niego)")
    for flag in ("train_start", "train_end", "eval_start", "eval_end"):
        parser.add_argument("--" + flag.replace("_", "-"), type=date.fromisoformat, default=getattr(defaults, flag),
                            help="Data UTC w formacie RRRR-MM-DD (włącznie)")
    parser.add_argument("--players", dest="target_players", type=int, default=defaults.target_players,
                        help="Liczba graczy z kompletem ruchów we wszystkich zbiorach")
    for flag, description in {
        "min_elo": "Dolna granica Elo gracza", "max_elo": "Górna granica Elo gracza",
        "train_moves": "Ruchy treningowe na gracza", "validation_moves": "Ruchy walidacyjne na gracza",
        "test_moves": "Ruchy testowe na gracza", "seed": "Ziarno losowania",
        "candidate_pool": "Liczba kandydatów sprawdzanych w jednej porcji",
        "threads": "Liczba wątków indeksowania Parquet",
        "max_files_per_month": "Limit losowanych plików w miesiącu do małej próby",
        "max_games_per_file": "Limit początkowych wierszy każdego pliku do małej próby",
    }.items():
        parser.add_argument("--" + flag.replace("_", "-"), type=int, default=getattr(defaults, flag),
                            help=description)
    parser.add_argument("--mode", choices=("simple", "advanced"), default=defaults.mode,
                        help="Oba tryby wymagają zegara, advanced stosuje też progi półruchu i czasu")
    parser.add_argument("--min-ply", type=int, default=defaults.min_ply, help="Pierwsze dozwolone ply (od zera)")
    parser.add_argument("--min-clock-seconds", type=float, default=defaults.min_clock_seconds,
                        help="Minimalny czas przed ruchem w trybie advanced")
    parser.add_argument("--speed", default=defaults.speed)
    parser.add_argument("--revision", default=defaults.revision, help="Gałąź lub identyfikator rewizji na HF")
    args = vars(parser.parse_args())
    destination = args.pop("output")
    try:
        manifest = build_dataset(destination, SamplingConfig(**args),
                                 progress=lambda stage, n: print(f"{stage}: {n:,}", flush=True))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Zapisano {manifest['rows']} w {(DATA_ROOT / destination).resolve()}")


if __name__ == "__main__":
    main()
