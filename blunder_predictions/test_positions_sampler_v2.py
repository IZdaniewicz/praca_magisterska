"""Małe testy samplera na lokalnych partycjach o schemacie Hugging Face."""

import json
import random
import tempfile
import unittest
from collections import Counter
from dataclasses import fields, replace
from datetime import date, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess
import pyarrow as pa
import pyarrow.parquet as pq
from fsspec.implementations.local import LocalFileSystem

from blunder_predictions import positions_sampler as v1
from blunder_predictions import positions_sampler_v2 as v2


MOVES = (
    "1. e4 {[%clk 0:10:00]} e5 {[%clk 0:10:00]} "
    "2. Nf3 {[%clk 0:02:30]} Nc6 {[%clk 0:02:12]} "
    "3. Bb5 {[%clk 0:00:10]} a6 {[%clk 0:00:09]} "
    "4. Ba4 {[%clk 0:00:08]} Nf6 {[%clk 0:00:18]} "
    "5. O-O {[%clk 0:00:20]} Be7 {[%clk 0:01:12]} "
    "6. Re1 {[%clk 0:00:19]} b5 {[%clk 0:00:15]} 1/2-1/2"
)


def game(game_id, day, **overrides):
    return {
        "Site": f"https://lichess.org/{game_id}", "Event": "Rated Rapid game",
        "White": "Alice", "Black": "Bob", "WhiteElo": 800, "BlackElo": 1600,
        "UTCDate": day, "UTCTime": time(13, 25, 54), "TimeControl": "600+0",
        "Result": "1/2-1/2", "Opening": "Ruy Lopez", "movetext": MOVES, **overrides,
    }


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = v2.SamplingConfig(
            train_start=date(2026, 5, 12), train_end=date(2026, 5, 31),
            eval_start=date(2026, 6, 3), eval_end=date(2026, 7, 31),
            min_elo=800, max_elo=1600, target_players=2, train_moves=2,
            validation_moves=1, test_moves=1, mode="advanced", threads=2,
        )

    def build(self, rows, name="result", config=None):
        paths = []
        for i, batch in enumerate(rows):
            path = self.root / f"shard-{i}.parquet"
            pq.write_table(pa.Table.from_pylist(batch), path, row_group_size=2)
            paths.append([str(path)])
        with patch.object(v2, "_source_files", return_value=("fixture", paths)), \
             patch.object(v2, "HfFileSystem", return_value=LocalFileSystem()):
            v2.build_dataset(self.root / name, config or self.config)
        return self.root / name

    def test_splits_clocks_and_pgn(self):
        cfg = self.config
        training = game("training", cfg.train_end)
        later = game("later", cfg.eval_start)
        rows = [[game("early", date(2026, 5, 11)), training, training,
                 game("gap", date(2026, 6, 1)), game("blitz", cfg.train_end, Event="Rated Blitz game"),
                 game("no-clock", cfg.train_start, movetext="1. e4 e5 1/2-1/2")],
                [later, game("late", date(2026, 8, 1)), later]]
        output = self.build(rows)
        samples = v1.load_samples(output)
        self.assertEqual(v1.read_manifest(output)["rows"], {"train": 4, "validation": 2, "test": 2})
        self.assertEqual({g.game_id: len(g.positions) for g in v1.iter_sampled_games(output)},
                         {"training": 13, "later": 13})
        self.assertEqual(len({(s.game_id, s.ply) for s in samples}), len(samples))
        self.assertEqual(Counter((s.player_id, s.split) for s in samples), {
            (p, split): qty for p in ("alice", "bob") for split, qty in cfg.quotas.items()
        })
        expected = {6: ("white", 10), 9: ("black", 18), 10: ("white", 20), 11: ("black", 72)}
        for s in samples:
            self.assertIsInstance(s, v1.PreMoveClockSample)
            self.assertEqual(set(vars(s)), {f.name for f in fields(v1.MoveSample)})
            self.assertEqual((s.color, s.clock_seconds), expected[s.ply])
            self.assertEqual(s.game_id, "training" if s.split == "train" else "later")
            board = chess.Board(s.fen)
            self.assertEqual(board.ply(), s.ply)
            self.assertEqual(board.parse_san(s.move_san).uci(), s.move_uci)
        again = self.build(rows, "repeated")
        for file in output.iterdir():
            self.assertEqual(file.read_bytes(), (again / file.name).read_bytes())

    def test_missing_clocks_and_first_moves_in_simple(self):
        raw = game("g", self.config.train_start,
                   movetext=MOVES.replace("{[%clk 0:02:30]}", "{[%eval 0.1]}"))
        samples, _ = v2._take_moves(raw, "g", True, {True: "alice", False: "bob"}, {"alice": 100, "bob": 100},
                                    replace(self.config, mode="simple"), random.Random(0))
        clocks = {r.ply: r.clock_seconds for rows in samples.values() for r in rows}
        self.assertEqual(clocks[0], 600)
        self.assertEqual(clocks[1], 600)
        self.assertNotIn(2, clocks)
        self.assertNotIn(4, clocks)
        self.assertEqual(clocks[6], 10)
        self.assertEqual(clocks[7], 9)

    def test_fallback_after_clockless_candidates_and_per_game_elo(self):
        rows = []
        for i, day in enumerate((self.config.train_start, self.config.eval_end)):
            rows.append([game(f"empty{i}{j}", day, White="Aardvark", BlackElo=1700,
                              movetext="1. e4 1/2-1/2") for j in range(4)]
                        + [game(f"good{i}", day, BlackElo=1601)])
        cfg = replace(self.config, target_players=1, candidate_pool=1)
        output = self.build(rows, config=cfg)
        self.assertEqual(v1.read_manifest(output)["players"], ["alice"])
        self.assertEqual({r.opponent_elo for r in v1.iter_samples(output)}, {1601})
        with self.assertRaisesRegex(ValueError, "1 z 2"):
            self.build(rows, "insufficient", replace(cfg, target_players=2))
        self.assertFalse((self.root / "insufficient").exists())

    def test_duplicate_games_cannot_fill_a_quota(self):
        training = game("same", self.config.train_start)
        later = game("other", self.config.eval_end)
        cfg = replace(self.config, target_players=1, train_moves=3)
        with self.assertRaisesRegex(ValueError, "0 z 1"):
            self.build([[training, training, training], [later]], config=cfg)

    def test_missing_months_checked_before_parquet_access(self):
        info = SimpleNamespace(sha="revision", siblings=[
            SimpleNamespace(rfilename="data/year=2026/month=05/train-00000.parquet"),
        ])
        with patch.object(v2, "HfApi") as api, patch.object(v2, "HfFileSystem") as fs:
            api.return_value.dataset_info.return_value = info
            with self.assertRaisesRegex(ValueError, "2026-06, 2026-07"):
                v2.build_dataset(self.root / "missing", self.config)
            fs.assert_not_called()

    def test_legacy_rows_keep_their_clock_interpretation(self):
        raw = game("g", self.config.train_end)
        samples, _ = v2._take_moves(raw, "g", True, {True: "alice"}, {"alice": 1}, self.config, random.Random(2))
        (self.root / "train.jsonl").write_text(json.dumps(vars(samples["alice"][0])), encoding="utf-8")
        self.assertIs(type(v1.load_samples(self.root, split="train")[0]), v1.MoveSample)

    def test_predictor_receives_pre_move_time_for_nonconsecutive_rows(self):
        import torch
        from blunder_predictions import blunder_predictor_inputs as inputs

        output = self.build([[game("a", self.config.train_start)], [game("b", self.config.eval_end)]])
        rows = v1.load_samples(output, split="train", player="Alice")[::-1]
        with patch.object(inputs, "get_shared_engine") as engine, \
             patch.object(inputs, "tokenize_board", return_value=torch.zeros(1)), \
             patch.object(inputs, "get_historical_tokens", return_value=torch.zeros(1)) as tokens:
            engine.return_value.prepared_inputs = 1
            engine.return_value.is_blunder.return_value = False
            prepared = inputs.BlunderPredictorInput.from_samples(SimpleNamespace(history=1), rows, "train")
        self.assertEqual(prepared.clock_seconds.tolist(), [20, 10])
        self.assertEqual([call.kwargs["clk_left_before"] for call in tokens.call_args_list], [20, 10])


if __name__ == "__main__":
    unittest.main()
