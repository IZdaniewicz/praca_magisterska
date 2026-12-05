import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import torch
from torch import nn

from blunder_predictions import blunder_predictor_inputs as inputs
from blunder_predictions import blunder_predictor_pipelines as pipeline
from blunder_predictions.board_cache import BoardTokenCache
from blunder_predictions.feature_cache import prepare_features
from blunder_predictions.maia_features_extractor import MaiaFeatureExtractor
from blunder_predictions.positions_sampler import MoveSample, PreMoveClockSample


class TinyMaia(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_projection = nn.Linear(12 * cfg.history + 3 * cfg.include_time_info + 2, cfg.dim_vit)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([nn.Linear(cfg.dim_vit, cfg.dim_vit)])

    def interpolate_elo(self, elos):
        return elos.float().unsqueeze(1) / 1000


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = BoardTokenCache(self.root / "cache")
        self.cfg = SimpleNamespace(history=3, include_time_info=False, dim_vit=8)
        self.engine = Mock(prepared_inputs=1)
        self.engine.is_blunder.return_value = 0
        self.enterContext(patch.object(inputs, "get_shared_engine", return_value=self.engine))
        self.enterContext(patch.object(pipeline, "get_shared_engine", return_value=self.engine))
        row = PreMoveClockSample(
            "train", "a", "A", 1420, "white", "B", 1450, "rapid", "600+2",
            "2024-01-03", "game", "*", 0, chess.STARTING_FEN, "e2e4", "e4", 579.37,
        )
        self.rows = [row, replace(row, fen=row.fen.replace("KQkq - 0 1", "- - 4 15")),
                     replace(row, clock_seconds=19.23), replace(row, opponent_elo=1451),
                     replace(row, fen=row.fen.replace(" w ", " b "), move_uci="e7e5")]

    def test_board_tokens_match_maia_and_ignore_only_unused_fen_fields(self):
        for clocks in (False, True):
            self.cfg.include_time_info = clocks
            for rows in (self.rows, [MoveSample(**asdict(s)) for s in self.rows]):
                plain = inputs.BlunderPredictorInput.from_samples(self.cfg, rows, "old")
                packed = inputs.BlunderPredictorInput.from_samples(self.cfg, rows, "new", board_cache=self.cache)
                self.assertTrue(torch.equal(plain.tokens, packed.tokens))
                self.assertTrue(torch.equal(plain.clock_seconds, packed.clock_seconds))
        with sqlite3.connect(self.cache.path) as db:
            self.assertEqual(db.execute("select count(*) from boards").fetchone()[0], 2)
        with patch("blunder_predictions.board_cache.tokenize_board", side_effect=AssertionError):
            self.cache.encode(list(reversed(self.rows)))

    def test_splits_survive_restart_and_invalidate_on_changed_content(self):
        src = self.root / "data"
        src.mkdir()
        (src / "manifest.json").write_text(json.dumps({"clock_seconds": "before_move"}))
        line = json.dumps(asdict(self.rows[0]))
        for split in ("train", "validation", "test"):
            (src / f"{split}.jsonl").write_text(line)
        directory = str(self.cache.path.parent)
        pipeline.prepare_splits(src, self.cfg, directory)
        self.engine.reset_mock()
        with patch.object(pipeline, "load_samples", side_effect=AssertionError):
            pipeline.prepare_splits(src, self.cfg, directory)
        self.engine.is_blunder.assert_not_called()
        (src / "train.jsonl").write_text(line.replace("1420", "1421"))
        next((Path(directory) / "splits").glob("test-*.pt")).write_bytes(b"partial")
        prepared = pipeline.prepare_splits(src, self.cfg, directory)
        self.assertEqual(prepared["train"].player_elos.tolist(), [1421])
        self.assertEqual(self.engine.is_blunder.call_count, 2)

    def test_features_respect_elo_time_weights_and_persist_before_pooling(self):
        for clocks in (False, True):
            self.cfg.include_time_info = clocks
            model = MaiaFeatureExtractor(TinyMaia(self.cfg))
            rows = inputs.BlunderPredictorInput.from_samples(self.cfg, self.rows, "train", board_cache=self.cache)
            def build():
                return prepare_features(model, {"train": rows, "test": rows}, self.root,
                                        torch.device("cpu"), 0, multi_gpu=False, batch_size=2,
                                        log=lambda message: None)
            first = build()["train"]
            direct = model(rows.tokens, rows.player_elos, rows.opponent_elos)
            torch.testing.assert_close(direct[0], direct[3])  # Fixed Elo is broadcast to the batch.
            torch.testing.assert_close(first.feature_table[first.feature_rows], direct)
            ids = first.feature_rows.tolist()
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(ids[0] == ids[2], not clocks)
            self.assertNotEqual(ids[0], ids[3])
            with patch.object(model, "forward", side_effect=AssertionError):
                warm = build()["test"]
                torch.testing.assert_close(warm.feature_table[warm.feature_rows], direct)
            with torch.no_grad():
                model.maia.token_projection.bias.add_(1)
            changed = build()["train"]
            self.assertFalse(torch.equal(changed.feature_table[changed.feature_rows], direct))
            model.fixed_elo = 1600
            with patch.object(model, "forward", wraps=model.forward) as forward:
                build()
                self.assertGreater(forward.call_count, 0)


if __name__ == "__main__":
    unittest.main()
