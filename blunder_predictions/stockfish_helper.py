import chess
import pickle
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from filelock import FileLock
from stockfish import Stockfish, StockfishException
from paths_config.paths import STOCKFISH_PATH

DEFAULT_DEPTH = 12
DEFAULT_THREADS = 12
DEFAULT_CPL = 200


class _TimedStockfish(Stockfish):
    """Bound blocking UCI reads, including searches which keep emitting info."""

    def __init__(self, *args, **kwargs):
        self.deadline = monotonic() + 30
        self._lines = Queue()
        self._reader = None
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _read_output(stream, lines):
        try:
            for line in stream:
                lines.put(line.strip())
        finally:
            lines.put(None)

    def _read_line(self):
        if self._reader is None:
            self._reader = Thread(
                target=self._read_output, args=(self._stockfish.stdout, self._lines), daemon=True,
            )
            self._reader.start()
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Przekroczono czas odpowiedzi Stockfisha")
        try:
            line = self._lines.get(timeout=remaining)
        except Empty as error:
            raise TimeoutError("Przekroczono czas odpowiedzi Stockfisha") from error
        if line is None:
            raise StockfishException("Stockfish zamknął wyjście UCI")
        if getattr(self, "_debug_view", False):
            print(line)
        return line

    def close(self):
        process = getattr(self, "_stockfish", None)
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            if self._reader is not None:
                self._reader.join(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()

    def __del__(self):
        self.close()


class StockfishEvaluatorEngine():
    sf: Stockfish
    sf_cache: dict[tuple[str,str], int]
    cpl_blunder_threshold: int 
    def __init__(
        self,
        depth: int = DEFAULT_DEPTH,
        engine_path: str | Path = STOCKFISH_PATH,
        threads: int = DEFAULT_THREADS,
        cpl_blunder_threshold: int = DEFAULT_CPL,
        cache_path: str | Path | None = None,
        evaluation_timeout: float = 10.0,
        retry_timeout: float = 30.0,
        ):
        if any(not math.isfinite(value) or value <= 0 for value in (evaluation_timeout, retry_timeout)):
            raise ValueError("Limity czasu Stockfisha muszą być dodatnie i skończone")
        self.engine_path, self.depth, self.threads = str(engine_path), depth, threads
        self.evaluation_timeout, self.retry_timeout = evaluation_timeout, retry_timeout
        self.sf = None
        self.cpl_blunder_threshold = cpl_blunder_threshold
        self.cache_path = Path(cache_path) if cache_path is not None else (
            Path(__file__).resolve().parent / "evaluation_cache"
            / f"stockfish_depth{depth}_cpl{cpl_blunder_threshold}.pkl"
        )
        self.sf_cache = {}
        self.prepared_inputs = 0
        self.new_evaluations = 0
        self._cache_dirty = False
        self.load_cache()

    def load_cache(self) -> None:
        if self.cache_path.is_file():
            with self.cache_path.open("rb") as stream:
                self.sf_cache = pickle.load(stream)
        if self.sf_cache:
            print(f">> Wczytano cache Stockfisha: {len(self.sf_cache)} pozycji", flush=True)

    def save_cache(self) -> None:
        if not self._cache_dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.cache_path.with_suffix(self.cache_path.suffix + ".part")
        with FileLock(str(self.cache_path) + ".lock", timeout=30):
            if self.cache_path.is_file():
                with self.cache_path.open("rb") as stream:
                    self.sf_cache.update(pickle.load(stream))
            try:
                with temporary_path.open("wb") as stream:
                    pickle.dump(self.sf_cache, stream, protocol=pickle.HIGHEST_PROTOCOL)
                temporary_path.replace(self.cache_path)
                self._cache_dirty = False
                print(f">> Zapisano cache Stockfisha: {len(self.sf_cache)} pozycji", flush=True)
            finally:
                temporary_path.unlink(missing_ok=True)

    def _remember(self, fen: str, player_move: str, result: int) -> int:
        self.sf_cache[(fen, player_move)] = result
        self._cache_dirty = True
        self.new_evaluations += 1
        if self.new_evaluations % 10_000 == 0:
            self.save_cache()
        return result

    def is_blunder(self, fen: str, player_move: str) -> int:
        sf_cache = self.sf_cache
        self.prepared_inputs += 1
        if((fen,player_move) in sf_cache):
            return sf_cache[(fen,player_move)]
        board = chess.Board(fen)
        move = chess.Move.from_uci(player_move)

        if move not in board.legal_moves:
            raise ValueError(f"Illegal move: {player_move}")

        if not board.is_valid():
            raise ValueError(f"Niepoprawna pozycja: {fen}")
        attempts = ((self.threads, self.evaluation_timeout), (1, self.retry_timeout))
        for attempt, (threads, timeout) in enumerate(attempts):
            try:
                if self.sf is None:
                    self.sf = _TimedStockfish(
                        path=self.engine_path, depth=self.depth,
                        parameters={"Threads": threads, "Hash": 256},
                    )
                    self.sf.set_turn_perspective(False)
                self.sf.deadline = monotonic() + timeout
                result = self._evaluate(board.copy(), player_move)
            except (TimeoutError, StockfishException, BrokenPipeError) as error:
                self.close()
                if attempt == 1:
                    self.save_cache()
                    raise TimeoutError(
                        f"Stockfish nie ukończył depth={self.depth}. FEN={fen}, ruch={player_move}"
                    ) from error
                print(
                    f">> Stockfish przekroczył limit lub przerwał analizę ({error}). "
                    f"Ponawiam depth={self.depth} na 1 wątku, limit {self.retry_timeout:g} s. "
                    f"FEN={fen}, ruch={player_move}", flush=True,
                )
            except BaseException:
                self.close()
                raise
            else:
                # Resume configured parallelism for the following position.
                if threads != self.threads:
                    self.close()
                return self._remember(fen, player_move, result)

    def close(self):
        if self.sf is not None:
            self.sf.close()
            self.sf = None

    def _evaluate(self, board: chess.Board, player_move: str) -> int:
        sf = self.sf
        cpl_threshold = self.cpl_blunder_threshold
        perspective = 1 if board.turn == chess.WHITE else -1

        # Każda próbka rozpoczyna niezależną analizę. Starsze wersje wrappera
        # wysyłały ucinewgame automatycznie w set_fen_position().
        if hasattr(sf, "send_ucinewgame_command"):
            sf.send_ucinewgame_command()
        sf.set_fen_position(board.fen())
        best = sf.get_top_moves(1)[0]

        if best["Move"] == player_move:
            return 0

        # Natychmiastowy mat wykonany przez gracza
        board.push_uci(player_move)
        if board.is_checkmate():
            return 0

        if hasattr(sf, "send_ucinewgame_command"):
            sf.send_ucinewgame_command()
        sf.set_fen_position(board.fen())
        player_eval = sf.get_evaluation()

        best_cp = best["Centipawn"]
        best_mate = best["Mate"]

        player_cp = player_eval["value"] if player_eval["type"] == "cp" else None
        player_mate = player_eval["value"] if player_eval["type"] == "mate" else None

        # Ewaluacje z perspektywy gracza wykonującego ruch
        if best_cp is not None:
            best_cp *= perspective
        if best_mate is not None:
            best_mate *= perspective
        if player_cp is not None:
            player_cp *= perspective
        if player_mate is not None:
            player_mate *= perspective

        # Najlepszy ruch prowadzi do wymuszonego mata dla gracza
        if best_mate is not None and best_mate > 0:
            result =  int(player_mate is None or player_mate < 0)
            return result

        # Najlepszy ruch oznacza wymuszoną przegraną
        if best_mate is not None and best_mate < 0:
            return 0

        # Ruch gracza prowadzi do wymuszonej przegranej
        if player_mate is not None:
            result = int(player_mate < 0)
            return result

        # Standardowy Centipawn Loss
        cpl = best_cp - player_cp
        result = int(cpl >= cpl_threshold)
        return result
    


_shared_engine = None

def get_shared_engine():
    global _shared_engine
    if(_shared_engine is None):
        _shared_engine = StockfishEvaluatorEngine()
    return _shared_engine
