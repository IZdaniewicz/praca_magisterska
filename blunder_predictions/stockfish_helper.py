import chess
import pickle
from pathlib import Path
from stockfish import Stockfish
from paths_config.paths import STOCKFISH_PATH

class StockfishEvaluatorEngine():
    sf: Stockfish
    sf_cache: dict[tuple[str,str], int]
    cpl_blunder_threshold: int 
    def __init__(
        self,
        depth: int = 12,
        engine_path: str | Path = STOCKFISH_PATH,
        threads: int = 4,
        cpl_blunder_threshold: int = 100,
        cache_path: str | Path | None = None,
        ):
        self.sf =  Stockfish(
            path=str(engine_path),
            depth=depth,
            parameters={
                "Threads": threads,
                "Hash": 256,
            })
        self.sf.set_turn_perspective(False)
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
        if self.cache_path.exists():
            with self.cache_path.open("rb") as stream:
                self.sf_cache = pickle.load(stream)
            print(f">> Wczytano cache Stockfisha: {len(self.sf_cache)} pozycji", flush=True)

    def save_cache(self) -> None:
        if not self._cache_dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.cache_path.with_suffix(self.cache_path.suffix + ".part")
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
        sf = self.sf
        sf_cache = self.sf_cache
        cpl_threshold = self.cpl_blunder_threshold
        self.prepared_inputs += 1
        if((fen,player_move) in sf_cache):
            return sf_cache[(fen,player_move)]
        board = chess.Board(fen)
        move = chess.Move.from_uci(player_move)

        if move not in board.legal_moves:
            raise ValueError(f"Illegal move: {player_move}")

        perspective = 1 if board.turn == chess.WHITE else -1

        sf.set_fen_position(fen)
        best = sf.get_top_moves(1)[0]

        if best["Move"] == player_move:
            return self._remember(fen, player_move, 0)

        # Natychmiastowy mat wykonany przez gracza
        board.push(move)
        if board.is_checkmate():
            return self._remember(fen, player_move, 0)

        sf.make_moves_from_current_position([player_move])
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
            return self._remember(fen, player_move, result)

        # Najlepszy ruch oznacza wymuszoną przegraną
        if best_mate is not None and best_mate < 0:
            return self._remember(fen, player_move, 0)

        # Ruch gracza prowadzi do wymuszonej przegranej
        if player_mate is not None:
            result = int(player_mate < 0)
            return self._remember(fen, player_move, result)

        # Standardowy Centipawn Loss
        cpl = best_cp - player_cp
        result = int(cpl >= cpl_threshold)
        return self._remember(fen, player_move, result)
    


_shared_engine = None

def get_shared_engine():
    global _shared_engine
    if(_shared_engine is None):
        _shared_engine = StockfishEvaluatorEngine()
    return _shared_engine
