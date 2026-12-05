import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from time import monotonic
from unittest.mock import Mock, patch

from stockfish import StockfishException

from blunder_predictions.stockfish_helper import StockfishEvaluatorEngine, _TimedStockfish


FEN = "8/8/7p/4k1p1/6B1/6K1/7P/8 w - - 2 47"
MOVE = "h2h3"


class StockfishTimeoutTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "labels.pkl"

    def engine(self):
        engine = StockfishEvaluatorEngine(cache_path=self.path)
        self.addCleanup(engine.close)
        return engine

    def backend(self):
        backend = Mock()
        backend.get_top_moves.return_value = [{"Move": "g4h5", "Centipawn": 10, "Mate": None}]
        backend.get_evaluation.return_value = {"type": "cp", "value": 0}
        return backend

    def test_slow_post_move_search_retries_and_caches_only_completed_result(self):
        first, retry = self.backend(), self.backend()
        first.get_evaluation.side_effect = TimeoutError("slow position")
        with patch("blunder_predictions.stockfish_helper._TimedStockfish", side_effect=[first, retry]) as factory:
            engine = self.engine()
            self.assertEqual(engine.is_blunder(FEN, MOVE), 0)
            self.assertEqual(engine.new_evaluations, 1)
            self.assertEqual([call.kwargs["depth"] for call in factory.call_args_list], [12, 12])
            self.assertEqual([call.kwargs["parameters"]["Threads"] for call in factory.call_args_list], [12, 1])
            self.assertEqual(first.send_ucinewgame_command.call_count, 2)
            first.close.assert_called_once()
            retry.close.assert_called_once()
            self.assertEqual(engine.is_blunder(FEN, MOVE), 0)
            self.assertEqual(factory.call_count, 2)
            engine.save_cache()
            resumed = self.engine()
            self.assertEqual(resumed.is_blunder(FEN, MOVE), 0)
            self.assertEqual(factory.call_count, 2)

    def test_failed_retry_saves_previous_results_and_never_labels_failed_position(self):
        backend = self.backend()
        backend.get_top_moves.side_effect = TimeoutError("no response")
        with patch("blunder_predictions.stockfish_helper._TimedStockfish", return_value=backend):
            engine = self.engine()
            engine._remember("previous", "move", 1)
            with self.assertRaisesRegex(TimeoutError, "depth=12"):
                engine.is_blunder(FEN, MOVE)
            self.assertNotIn((FEN, MOVE), engine.sf_cache)
            self.assertEqual(engine.new_evaluations, 1)
            self.assertEqual(self.engine().sf_cache, {("previous", "move"): 1})
            self.assertEqual(backend.close.call_count, 2)

    def test_interruption_closes_engine_without_caching_unfinished_result(self):
        backend = self.backend()
        backend.get_evaluation.side_effect = KeyboardInterrupt()
        with patch("blunder_predictions.stockfish_helper._TimedStockfish", return_value=backend):
            engine = self.engine()
            with self.assertRaises(KeyboardInterrupt):
                engine.is_blunder(FEN, MOVE)
            backend.close.assert_called_once()
            self.assertEqual(engine.sf_cache, {})

    def reader(self):
        reader = _TimedStockfish.__new__(_TimedStockfish)
        reader._reader = None
        reader._lines = Queue()
        reader.deadline = monotonic() + 0.1
        self.addCleanup(reader.close)
        return reader

    def test_silent_process_has_deadline_and_is_reaped(self):
        reader = self.reader()
        reader._stockfish = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        with self.assertRaises(TimeoutError):
            reader._read_line()
        reader.close()
        self.assertIsNotNone(reader._stockfish.poll())
        self.assertFalse(reader._reader.is_alive())

    def test_info_output_does_not_extend_deadline_and_eof_fails(self):
        reader = self.reader()
        reader._reader = True
        reader._lines.put("info depth 11")
        reader.deadline = monotonic() - 1
        with self.assertRaises(TimeoutError):
            reader._read_line()
        reader.deadline = monotonic() + 1
        self.assertEqual(reader._read_line(), "info depth 11")
        reader._lines.put(None)
        with self.assertRaises(StockfishException):
            reader._read_line()


if __name__ == "__main__":
    unittest.main()
