"""CPU integration checks; no checkpoints, Stockfish or training data downloaded."""

from collections import deque
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chess
import torch
from torch import nn
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.models import MAIA3Model
from maia3.uci import parse_args

from blunder_predictions.blunder_predictor import (
    CustomBlunderPredictor, CustomBlunderPredictorWithEmbeddings,
    PersonalizedBlunderPredictor, RokachBlunderPredictor,
)
from blunder_predictions.blunder_predictor_inputs import BlunderPredictorInput
from blunder_predictions.blunder_predictor_pipelines import prepare_splits, train_custom_predictor
from blunder_predictions.board_cache import BoardTokenCache
from blunder_predictions.metrics import MetricAccumulator
from blunder_predictions.positions_sampler import MoveSample, PreMoveClockSample, load_samples
from blunder_predictions.test_personalized_predictor import DummyMaia, DummyBackbone, make_inputs
from sandbox_architectures import ARCHITECTURES, build_parser, experiment_specs, build_predictor
from sandbox_architectures import main as run_experiments


class PredictorHeadTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.samples = make_inputs()

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def make_model(self, architecture, family="embedding", pooling="attention"):
        maia = DummyMaia()
        kwargs = dict(head_architecture=architecture, pooling_method=pooling,
                      linear_hidden_dim=16, token_dim=8, attention_heads=2)
        if family == "simple":
            model = CustomBlunderPredictor(maia, **kwargs)
        elif family == "personalized":
            model = PersonalizedBlunderPredictor(maia, ["a", "b"], variant="both",
                                                embedding_dim=4, **kwargs)
        elif family == "rokach":
            model = RokachBlunderPredictor(maia, ["a", "b"], embedding_dim=4,
                                          board_hidden_dim=8, deep_hidden_dim=8, **kwargs)
        else:
            model = CustomBlunderPredictorWithEmbeddings(maia, ["a", "b"],
                                                        embedding_dim=4, **kwargs)
        model.backbone = DummyBackbone(maia)
        return model

    def inputs_for(self, model):
        return (self.samples.with_player_indices(model.player_to_idx)
                if hasattr(model, "player_to_idx") else self.samples)

    def test_all_architectures_poolings_families_train_every_parameter(self):
        for architecture in ("mlp", "residual_mlp", "token_projection", "cnn", "transformer"):
            for pooling in ("mean", "meanmax", "attention", "gated_attention"):
                for family in ("simple", "embedding", "personalized", "rokach"):
                    if family == "rokach" and architecture == "residual_mlp":
                        continue
                    with self.subTest(architecture=architecture, pooling=pooling, family=family):
                        model = self.make_model(architecture, family, pooling)
                        params = model.trainable_parameters()
                        self.assertEqual(len(params), len({id(p) for p in params}))
                        self.assertEqual({id(p) for p in params},
                                         {id(p) for p in model.parameters() if p.requires_grad})
                        data = self.inputs_for(model)
                        logits = model._batch_logits(data, torch.arange(3), "cpu")
                        self.assertEqual(logits.shape, (3,))
                        loss = nn.functional.binary_cross_entropy_with_logits(logits, data.labels)
                        loss.backward()
                        for name, parameter in model.named_parameters():
                            if parameter.requires_grad:
                                self.assertIsNotNone(parameter.grad, name)
                                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertIsNone(model.backbone.maia.weight.grad)
                        if hasattr(model, "player_embedding"):
                            self.assertEqual(model.player_embedding.weight.grad[0].abs().sum(), 0)
                        torch.optim.AdamW(params, lr=1e-3).step()
                        model.eval()
                        self.assertEqual(model._batch_logits(data, torch.tensor([2]), "cpu").shape, (1,))

    def test_legacy_mlp_keys_and_forward(self):
        for dropout in (None, 0.2):
            model = CustomBlunderPredictor(DummyMaia(), linear_hidden_dim=16, dropout=dropout)
            layers = [nn.Linear(10, 16), nn.LayerNorm(16), nn.GELU()]
            if dropout is not None:
                layers.append(nn.Dropout(dropout))
            layers.extend([nn.Linear(16, 8), nn.GELU()])
            if dropout is not None:
                layers.append(nn.Dropout(dropout))
            legacy = nn.Sequential(*layers, nn.Linear(8, 1))
            legacy.load_state_dict(model.head.state_dict(), strict=True)
            x = torch.randn(3, 10)
            torch.testing.assert_close(model.head.eval()(x), legacy.eval()(x))
            self.assertFalse(any(k.startswith("square_encoder") for k in model.state_dict()))

    def test_pipeline_checkpoint_roundtrip_all_heads(self):
        prepared = {split: self.samples for split in ("train", "validation", "test")}
        for name, options in ARCHITECTURES.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                model = self.make_model(options["head_architecture"], pooling=options["pooling_method"])
                with redirect_stdout(io.StringIO()):
                    result = train_custom_predictor(model, directory, directory, epochs=1,
                                                    prepared_inputs=prepared, batch_size=2,
                                                    device="cpu", thresholds=(0.25, 0.5))
                self.assertEqual(result["architecture"]["head_architecture"], options["head_architecture"])
                self.assertEqual(result["trainable_parameters"], sum(p.numel() for p in model.trainable_parameters()))
                restored = self.make_model(options["head_architecture"], pooling=options["pooling_method"])
                restored.load_state_dict(torch.load(Path(directory) / "probe.pt", weights_only=True))
                data = self.inputs_for(model)
                torch.testing.assert_close(model.eval()._batch_logits(data, torch.arange(3), "cpu"),
                                           restored.eval()._batch_logits(data, torch.arange(3), "cpu"))

    def test_real_maia_backbone_is_frozen_and_fixed_elo_is_isolated(self):
        cfg = parse_args(["--model", "maia3-23m", "--device", "cpu"])
        cfg.dim_vit, cfg.dim_emb, cfg.num_blocks, cfg.num_heads = 16, 4, 7, 2
        cfg.head_hid_dim, cfg.mlp_ratio, cfg.history = 8, 2, 1
        for architecture in ("mlp", "residual_mlp", "token_projection", "cnn", "transformer"):
            model = CustomBlunderPredictor(MAIA3Model(cfg), head_architecture=architecture,
                                           token_dim=8, attention_heads=2, fixed_backbone_elo=1500)
            model.train()
            self.assertFalse(model.backbone.maia.training)
            x = torch.randn(2, 64, 12 + (3 if cfg.include_time_info else 0))
            rating = torch.tensor([1000, 2000])
            activations = model.backbone(x, rating, rating.flip(0))
            torch.testing.assert_close(activations, model.backbone(x, rating + 500, rating + 1000))
            self.assertFalse(activations.requires_grad)
            model(x, rating, rating, torch.tensor([5, 10]),
                  torch.tensor([[600., 0.]] * 2), torch.tensor([400., 500.])).sum().backward()
            self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))

    def test_spatial_heads_reject_pooled_input_and_invalid_configuration(self):
        for architecture in ("cnn", "transformer"):
            with self.assertRaisesRegex(ValueError, "64"):
                self.make_model(architecture).pool_features(torch.randn(2, 6))
        for kwargs in ({"head_architecture": "oops"}, {"head_depth": 0},
                       {"pooling_method": "oops"}, {"dropout": 1},
                       {"head_architecture": "transformer", "token_dim": 7}):
            with self.assertRaises(ValueError):
                CustomBlunderPredictor(DummyMaia(), **kwargs)
        with self.assertRaises(ValueError):
            self.make_model("residual_mlp", "rokach")

    def test_experiment_defaults_and_factories(self):
        args = build_parser().parse_args([])
        specs = list(experiment_specs(args))
        self.assertEqual(len(specs), 12)
        for spec in specs:
            self.assertEqual(spec["predictor_kwargs"]["fixed_backbone_elo"], 1500)
            self.assertEqual(spec["training"]["batch_size"], 4048)
            model = build_predictor(DummyMaia(), ["a", "b"], spec, "cpu")
            self.assertEqual(model.backbone.fixed_elo, 1500)
        actual = build_parser().parse_args(["--actual-backbone-elo"])
        self.assertIsNone(actual.fixed_backbone_elo)

    def test_histogram_ap_handles_ties_and_single_class(self):
        for probabilities, labels, expected in (
            ([.9, .8, .7, .1], [1, 0, 1, 0], (1 + 2 / 3) / 2),
            ([.5, .5, .5], [1, 0, 0], 1 / 3),
            ([.7, .4], [1, 1], 1),
            ([.7, .4], [0, 0], None),
        ):
            metric = MetricAccumulator()
            metric.update(torch.logit(torch.tensor(probabilities)), torch.tensor(labels))
            actual = metric.result()["average_precision_approx"]
            if expected is None:
                self.assertIsNone(actual)
            else:
                self.assertAlmostEqual(actual, expected)

    def test_runner_writes_results_and_resumes_only_matching_data(self):
        prepared = {split: self.samples for split in ("train", "validation", "test")}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
                (root / name).write_text("{}\n")
            argv = ["--samples", str(root), "--output", str(root / "results"),
                    "--device", "cpu", "--architectures", "cnn", "--families", "embedding",
                    "--epochs", "1", "--batch-size", "2"]
            with patch("blunder_predictions.blunder_predictor_pipelines.configure_logger"), \
                 patch("blunder_predictions.blunder_predictor_pipelines.get_model", return_value=DummyMaia()), \
                 patch("blunder_predictions.blunder_predictor_pipelines.prepare_splits", return_value=prepared), \
                 patch("sandbox_architectures.build_predictor", side_effect=lambda *args: self.make_model("cnn")) as factory, \
                 redirect_stdout(io.StringIO()):
                run_experiments(argv)
                run_experiments(argv)
                self.assertEqual(factory.call_count, 1)
                (root / "train.jsonl").write_text('{"changed": true}\n')
                run_experiments(argv)
                self.assertEqual(factory.call_count, 2)
            summary = json.loads((root / "results/summary.json").read_text())
            self.assertEqual(summary["selection_metric"], "validation.f1")
            self.assertEqual(len(summary["experiments"]), 1)
            self.assertEqual(len(list((root / "results").glob("*/probe.pt"))), 2)


class InputCompatibilityTests(unittest.TestCase):
    def sample(self):
        with (Path(__file__).resolve().parents[1] / "rapids_sampler/train.jsonl").open() as source:
            row = json.loads(source.readline())
        row["clock_seconds"] = 123.0
        return PreMoveClockSample(**row)

    def test_packed_tokens_match_maia_for_both_sides_and_time_modes(self):
        for turn in (chess.WHITE, chess.BLACK):
            board = chess.Board()
            board.turn = turn
            sample = SimpleNamespace(fen=board.fen())
            for history in (1, 8):
                for time_info in (False, True):
                    cfg = SimpleNamespace(history=history, include_time_info=time_info)
                    packed = BoardTokenCache("unused").encode([sample])
                    inputs = BlunderPredictorInput(
                        packed, torch.tensor([1500]), torch.tensor([1500]), torch.zeros(1),
                        ("a",), torch.ones(1), torch.tensor([[600., 5.]]), torch.tensor([123.]),
                        history=history, include_time_info=time_info,
                        token_times=torch.tensor([[6., .05, 1.23]]) if time_info else None,
                    )
                    expected = get_historical_tokens(deque([tokenize_board(board)]), cfg,
                                                     600, 5, 123, 0)
                    torch.testing.assert_close(inputs.token_batch(torch.tensor([0]), "cpu")[0], expected)

    def test_pre_move_clock_survives_json_and_split_cache(self):
        sample = self.sample()
        cfg = SimpleNamespace(history=1, include_time_info=True)
        engine = SimpleNamespace(is_blunder=lambda *args: False, prepared_inputs=1,
                                 save_cache=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps({"clock_seconds": "before_move"}))
            for split in ("train", "validation", "test"):
                (root / f"{split}.jsonl").write_text(json.dumps(dict(asdict(sample), split=split)) + "\n")
            self.assertIsInstance(load_samples(root, split="train")[0], PreMoveClockSample)
            with patch("blunder_predictions.blunder_predictor_inputs.get_shared_engine", return_value=engine), \
                 patch("blunder_predictions.blunder_predictor_pipelines.get_shared_engine", return_value=engine), \
                 redirect_stdout(io.StringIO()):
                prepared = prepare_splits(root, cfg, root / "cache")
                cached = prepare_splits(root, cfg, root / "cache")
            for split in prepared:
                self.assertEqual(prepared[split].clock_seconds.item(), 123)
                torch.testing.assert_close(prepared[split].tokens, cached[split].tokens)
            (root / "manifest.json").write_text("{}")
            self.assertIs(type(load_samples(root, split="train")[0]), MoveSample)


if __name__ == "__main__":
    unittest.main()
