"""CPU smoke tests for the Rokach-inspired predictor and training interface."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from blunder_predictions.blunder_predictor import RokachBlunderPredictor
from blunder_predictions.blunder_predictor_pipelines import train_custom_predictor
from blunder_predictions.test_personalized_predictor import DummyMaia, DummyBackbone, make_inputs


class RokachPredictorTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.samples = make_inputs()

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)

    def make_model(self, pooling="meanmax"):
        maia = DummyMaia()
        model = RokachBlunderPredictor(
            maia, ["a", "b"], embedding_dim=25,
            deep_hidden_dim=32, deep_layers=1,
            linear_hidden_dim=128, head_layers=5, pooling_method=pooling,
        )
        model.backbone = DummyBackbone(maia)
        return model

    def test_forward_and_gradients(self):
        for pooling in ("mean", "meanmax", "attention"):
            with self.subTest(pooling=pooling):
                model = self.make_model(pooling)
                samples = self.samples.with_player_indices(model.player_to_idx)
                self.assertEqual(samples.player_indices.tolist(), [1, 2, 0])
                self.assertIsNot(model.player_embedding.weight, model.factor_embedding.weight)
                params = model.trainable_parameters()
                self.assertEqual(len(params), len({id(p) for p in params}))
                self.assertEqual({id(p) for p in params},
                                 {id(p) for p in model.parameters() if p.requires_grad})
                logits = model._batch_logits(samples, torch.arange(3), "cpu")
                self.assertEqual(logits.shape, (3,))
                self.assertTrue(torch.isfinite(logits).all())
                F.binary_cross_entropy_with_logits(logits, samples.labels).backward()
                for embedding in (model.player_embedding, model.factor_embedding):
                    self.assertIsNotNone(embedding.weight.grad)
                    self.assertGreater(embedding.weight.grad[1:].abs().sum().item(), 0)
                    self.assertEqual(embedding.weight.grad[0].abs().sum().item(), 0)

    def test_unknown_player_has_zero_embeddings_even_if_padding_modified(self):
        model = self.make_model().eval()
        samples = self.samples.with_player_indices(model.player_to_idx)
        indices = torch.arange(3)
        before = model._batch_logits(samples, indices, "cpu")
        with torch.no_grad():
            model.player_embedding.weight[0].fill_(100)
            model.factor_embedding.weight[0].fill_(-100)
        after = model._batch_logits(samples, indices, "cpu")
        torch.testing.assert_close(before, after)

    def test_pipeline_and_checkpoint(self):
        model = self.make_model()
        prepared = {split: self.samples for split in ("train", "validation", "test")}
        with tempfile.TemporaryDirectory() as directory:
            result = train_custom_predictor(
                model, directory, directory, epochs=1, batch_size=2,
                prepared_inputs=prepared, device="cpu", thresholds=(0.25, 0.5),
            )
            path = Path(directory)
            saved = json.loads((path / "metrics.json").read_text())
            self.assertEqual(saved, result)
            self.assertEqual(result["predictor"], "rokach_deepfm")
            self.assertEqual(result["architecture"]["embedding_dim"], 25)
            self.assertEqual(result["player_to_idx"], {"a": 1, "b": 2})
            self.assertIn(result["threshold"], (0.25, 0.5))
            restored = self.make_model()
            restored.load_state_dict(torch.load(path / "probe.pt", weights_only=True))
            samples = self.samples.with_player_indices(model.player_to_idx)
            torch.testing.assert_close(
                restored.eval()._batch_logits(samples, torch.arange(3), "cpu"),
                model.eval()._batch_logits(samples, torch.arange(3), "cpu"),
            )


if __name__ == "__main__":
    unittest.main()
