"""Adresy, pobieranie i otwieranie strumieni Lichess."""

from __future__ import annotations

import io
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import zstandard


BASE_URL = "https://database.lichess.org"
PUZZLES_URL = f"{BASE_URL}/lichess_db_puzzle.csv.zst"
EVALUATIONS_URL = f"{BASE_URL}/lichess_db_eval.jsonl.zst"

Progress = Callable[[int, int | None], None]


def standard_games_url(year: int, month: int) -> str:
    """Zwróć URL miesięcznego eksportu standardowych partii rankingowych."""

    if year < 2013:
        raise ValueError("Eksport standardowych partii Lichess zaczyna się w 2013 roku")
    if not 1 <= month <= 12:
        raise ValueError("Miesiąc musi mieścić się w zakresie 1-12")
    name = f"lichess_db_standard_rated_{year:04d}-{month:02d}.pgn.zst"
    return f"{BASE_URL}/standard/{name}"


def _is_url(source: str | Path) -> bool:
    return isinstance(source, str) and urlparse(source).scheme in {"http", "https"}


@contextmanager
def open_text(
    source: str | Path | io.TextIOBase,
    *,
    encoding: str = "utf-8",
    timeout: float = 60.0,
) -> Iterator[io.TextIOBase]:
    """Otwórz lokalny plik, URL lub istniejący strumień tekstowy.

    URL jest czytany bezpośrednio, więc przerwanie iteracji pozwala pobrać tylko
    początkową część dużego zbioru bez zapisywania go na dysku. Przekazany
    strumień pozostaje otwarty po zakończeniu odczytu.
    """

    if isinstance(source, io.TextIOBase):
        yield source
        return

    name = urlparse(str(source)).path if _is_url(source) else str(source)
    with ExitStack() as stack:
        if _is_url(source):
            request = Request(str(source), headers={"User-Agent": "lichess-readers/1.0"})
            binary = stack.enter_context(urlopen(request, timeout=timeout))
        else:
            binary = stack.enter_context(Path(source).open("rb"))

        if name.lower().endswith(".zst"):
            reader = zstandard.ZstdDecompressor().stream_reader(binary)
            binary = stack.enter_context(reader)

        text = stack.enter_context(io.TextIOWrapper(binary, encoding=encoding, newline=""))
        yield text


def download_file(
    url: str,
    destination: str | Path,
    *,
    resume: bool = True,
    chunk_size: int = 4 * 1024 * 1024,
    timeout: float = 60.0,
    progress: Progress | None = None,
) -> Path:
    """Pobierz cały plik z możliwością wznowienia transferu z pliku ``.part``."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path

    partial = path.with_name(path.name + ".part")
    offset = partial.stat().st_size if resume and partial.exists() else 0
    headers = {"User-Agent": "lichess-readers/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    with urlopen(Request(url, headers=headers), timeout=timeout) as response:
        resumed = offset > 0 and getattr(response, "status", None) == 206
        downloaded = offset if resumed else 0
        length = response.headers.get("Content-Length")
        total = downloaded + int(length) if length and length.isdigit() else None
        with partial.open("ab" if resumed else "wb") as output:
            while chunk := response.read(chunk_size):
                output.write(chunk)
                downloaded += len(chunk)
                if progress:
                    progress(downloaded, total)

    os.replace(partial, path)
    return path


def download_prefix(
    url: str,
    destination: str | Path,
    max_bytes: int,
    *,
    chunk_size: int = 1024 * 1024,
    timeout: float = 60.0,
) -> Path:
    """Pobierz początkowe ``max_bytes`` skompresowanego pliku.

    Zstandard pozwala odczytać taki prefiks strumieniowo. Ostatni rekord może być
    niepełny, dlatego czytnik powinien wtedy działać z ``strict=False``.
    """

    if max_bytes <= 0:
        raise ValueError("max_bytes musi być większe od zera")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        url,
        headers={
            "User-Agent": "lichess-readers/1.0",
            "Range": f"bytes=0-{max_bytes - 1}",
        },
    )
    remaining = max_bytes
    temporary = path.with_name(path.name + ".part")
    with urlopen(request, timeout=timeout) as response, temporary.open("wb") as output:
        while remaining:
            chunk = response.read(min(chunk_size, remaining))
            if not chunk:
                break
            output.write(chunk)
            remaining -= len(chunk)
    os.replace(temporary, path)
    return path


def download_puzzles(destination: str | Path, **kwargs: object) -> Path:
    """Pobierz pełny eksport puzzli."""

    return download_file(PUZZLES_URL, destination, **kwargs)


def download_evaluations(destination: str | Path, **kwargs: object) -> Path:
    """Pobierz pełny eksport ewaluacji."""

    return download_file(EVALUATIONS_URL, destination, **kwargs)


def download_standard_games(
    year: int,
    month: int,
    destination: str | Path,
    **kwargs: object,
) -> Path:
    """Pobierz miesięczny eksport standardowych partii rankingowych."""

    return download_file(standard_games_url(year, month), destination, **kwargs)
