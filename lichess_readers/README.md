# lichess_readers

Mała, samodzielna biblioteka do pobierania i odczytu trzech zbiorów z
[Lichess Open Database](https://database.lichess.org/):

- puzzli `lichess_db_puzzle.csv.zst` oraz rozpakowanego `lichess_db_puzzle.csv`,
- ewaluacji `lichess_db_eval.jsonl.zst`,
- miesięcznych standardowych partii `*.pgn.zst`.

Pakiet nie ma CLI ani własnej konfiguracji. Zakłada, że `python-chess` oraz
`zstandard` są już zainstalowane. Nie importuje niczego z `lichess_data`, więc
można skopiować sam katalog `lichess_readers` do innego projektu.

`iter_games` przyjmuje także otwarty strumień tekstowy (np. `io.StringIO`),
którego nie zamyka po odczycie.

## Szybki start

```python
from lichess_readers import iter_positions

for position in iter_positions(
    "lichess_db_eval.jsonl.zst",
    "evaluation",
    limit=100,
):
    print(position.fen)
    print(position.best_move_uci, position.score, position.line_uci)
    board = position.board()
```

`iter_positions` zwraca zawsze bazowy model `Position`, niezależnie od tego, czy
źródłem jest JSONL, CSV czy PGN.

## Pobieranie

Pełne pliki są zapisywane najpierw jako `.part`, a przerwany transfer może zostać
wznowiony:

```python
from lichess_readers import (
    download_evaluations,
    download_puzzles,
    download_standard_games,
)

download_puzzles("data/lichess_db_puzzle.csv.zst")
download_evaluations("data/lichess_db_eval.jsonl.zst")
download_standard_games(
    2025,
    1,
    "data/lichess_db_standard_rated_2025-01.pgn.zst",
)
```

Dowolny bezpośredni URL można pobrać przez `download_file(url, destination)`.

### Tylko część danych

Najwygodniejszy sposób to czytanie URL bezpośrednio z limitem. Po osiągnięciu
limitu połączenie jest zamykane, więc cały plik nie trafia na dysk ani do pamięci:

```python
from lichess_readers import EVALUATIONS_URL, iter_evaluations

positions = list(iter_evaluations(EVALUATIONS_URL, limit=1000))
```

Można też zapisać początkowy fragment skompresowanego pliku:

```python
from lichess_readers import PUZZLES_URL, download_prefix, iter_puzzles

download_prefix(PUZZLES_URL, "data/puzzles_fragment.csv.zst", max_bytes=50_000_000)
puzzles = iter_puzzles("data/puzzles_fragment.csv.zst", strict=False)
```

Archiwa Lichess Zstandard są częściowo rozpakowywalne. Ostatni rekord fragmentu
może być ucięty, dlatego do takiego pliku należy przekazać `strict=False`.

## Odczyt strumieniowy i do pamięci

Funkcje `iter_*` zwracają leniwe iteratory:

```python
from lichess_readers import iter_evaluations, iter_games, iter_puzzles

evaluations = iter_evaluations("lichess_db_eval.jsonl.zst", limit=100)
puzzles = iter_puzzles("lichess_db_puzzle.csv.zst", limit=100)
games = iter_games("lichess_db_standard_rated_2025-01.pgn.zst", limit=10)
```

Jeżeli puzzle zostały już rozpakowane, wystarczy podać ścieżkę do `.csv`:

```python
from lichess_readers import iter_puzzles, load_puzzles

# Odczyt strumieniowy bez ładowania całego CSV do pamięci.
for puzzle in iter_puzzles("lichess_db_puzzle.csv", limit=100):
    print(puzzle.puzzle_id, puzzle.fen, puzzle.solution_uci)

# Odczyt do listy; pominięcie limitu wczyta cały plik.
puzzles = load_puzzles("lichess_db_puzzle.csv", limit=10_000)
```

Funkcje `load_*` materializują dane jako listę:

```python
from lichess_readers import load_evaluations, load_games, load_puzzles

puzzles = load_puzzles("lichess_db_puzzle.csv.zst", limit=10_000)
games = load_games("games.pgn.zst", limit=100)
evaluations = load_evaluations("lichess_db_eval.jsonl.zst", limit=10_000)
```

Pominięcie `limit` w `load_*` wczytuje cały zbiór i dla oficjalnych plików może
wymagać bardzo dużej ilości pamięci.

## Modele

### Position

Wspólny model pozycji zawiera:

- `fen` i metodę `board()` zwracającą `chess.Board`,
- `source`: `evaluation`, `puzzle` albo `game`,
- `move_uci` oraz jego rodzaj w `move_kind`,
- `score` i perspektywę oceny `score_pov`,
- `line_uci` z najlepszą linią lub rozwiązaniem,
- pełne `analyses` z wieloma wariantami ewaluacji,
- motywy puzzla oraz podstawowe dane partii.

`best_move_uci` zwraca ruch tylko dla ewaluacji i puzzli. W partii `move_uci`
jest ruchem rzeczywiście zagranym, a nie deklarowanym najlepszym ruchem.

### Score, PrincipalVariation i EngineAnalysis

```python
position = next(iter_evaluations("lichess_db_eval.jsonl.zst"))

print(position.score.cp, position.score.mate)
for analysis in position.analyses:
    print(analysis.depth, analysis.knodes)
    for variation in analysis.variations:
        print(variation.score, variation.moves_uci)
```

Ewaluacje JSONL są opisane z perspektywy strony na ruchu. Ewaluacje zapisane w
komentarzach PGN są normalizowane do perspektywy białych.

### Puzzle

```python
puzzle = next(iter_puzzles("lichess_db_puzzle.csv.zst"))

print(puzzle.source_fen)      # pozycja przed ruchem ustawiającym
print(puzzle.fen)             # pozycja pokazana rozwiązującemu
print(puzzle.setup_move_uci)
print(puzzle.solution_uci)
print(puzzle.rating, puzzle.themes)

position = puzzle.position()
```

### Game

```python
game = next(iter_games("games.pgn.zst"))

print(game.game_id, game.headers["Result"])
for position in game.positions:
    print(position.ply, position.fen, position.move_uci, position.score)
```

Ostatnia pozycja partii nie ma kolejnego ruchu. `iter_positions(..., "game")`
pomija ją domyślnie; można użyć `include_terminal=True`.

## Układ katalogu

```text
lichess_readers/
  __init__.py   publiczne importy
  lichess_io.py adresy, pobieranie i strumienie Zstandard
  models.py     modele danych
  readers.py    czytniki JSONL, CSV i PGN
  README.md     ten przewodnik
```
