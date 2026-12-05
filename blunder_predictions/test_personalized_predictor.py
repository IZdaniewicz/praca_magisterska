"""Small CPU checks for the personalized heads, without loading MAIA or Stockfish."""

import unittest
import json
import tempfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from blunder_predictions.blunder_predictor import PersonalizedBlunderPredictor
from blunder_predictions.blunder_predictor_inputs import BlunderPredictorInput
from blunder_predictions.blunder_predictor_pipelines import train_custom_predictor


class DummyMaia(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(dim_vit=6)
        self.weight = nn.Parameter(torch.ones(1))


class DummyBackbone(nn.Module):
    def __init__(self, maia):
        super().__init__()
        self.maia = maia

    def forward(self, tokens, self_elos, oppo_elos):
        return tokens


def make_inputs():
    return BlunderPredictorInput(
        tokens=torch.randn(3, 64, 6),
        player_elos=torch.tensor([1300, 1400, 1500]),
        opponent_elos=torch.tensor([1400, 1300, 1450]),
        labels=torch.tensor([1.0, 0.0, 1.0]),
        player_ids=("a", "b", "unknown"),
        plys=torch.tensor([10, 30, 50]),
        time_controls=torch.tensor([[600.0, 0.0]] * 3),
        clock_seconds=torch.tensor([500.0, 400.0, 300.0]),
    )


class PersonalizedBlunderPredictorTests(unittest.TestCase):
    def setUp(self):
        self.previous_num_threads = torch.get_num_threads()
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.maia = DummyMaia()
        self.samples = make_inputs()

    def tearDown(self):
        torch.set_num_threads(self.previous_num_threads)

    def make_model(self, variant, embedding_dim, pooling_method, num_embeddings=1):
        model = PersonalizedBlunderPredictor(
            self.maia, ["a", "b"], variant=variant,
            embedding_dim=embedding_dim, pooling_method=pooling_method,
            num_embeddings=num_embeddings,
            dropout=0.2,
        )
        model.backbone = DummyBackbone(self.maia)
        return model

    def test_all_variants_and_dimensions_train_through_pipeline_interface(self):
        for variant in ("bias", "interaction", "both"):
            for dim, count in product((8, 32, 64), (1, 3)):
                for pooling in ("attention", "meanmax"):
                    with self.subTest(variant=variant, dim=dim, count=count, pooling=pooling):
                        model = self.make_model(variant, dim, pooling, count)
                        samples = self.samples.with_player_indices(model.player_to_idx)
                        self.assertEqual(samples.player_indices.tolist(), [1, 2, 0])
                        self.assertEqual(model.requested_embedding_dim, dim)
                        self.assertEqual(len(model.player_embeddings), count)
                        self.assertEqual(
                            model.player_embedding.embedding_dim,
                            1 if variant == "bias" else dim,
                        )
                        trainable = list(model.trainable_parameters())
                        self.assertEqual(len(trainable), len({id(p) for p in trainable}))
                        self.assertEqual(
                            {id(p) for p in trainable},
                            {id(p) for p in model.parameters() if p.requires_grad},
                        )

                        model.eval()
                        indices = torch.arange(3)
                        logits = model._batch_logits(samples, indices, "cpu")
                        self.assertEqual(logits.shape, (3,))
                        self.assertTrue(torch.isfinite(logits).all())

                        x = torch.cat((
                            model.pool_features(samples.tokens),
                            model.move_features(
                                samples.plys, samples.time_controls, samples.clock_seconds,
                            ),
                        ), dim=-1)
                        self.assertTrue(torch.allclose(logits[2], model.head(x)[2, 0]))

                        loss = F.binary_cross_entropy_with_logits(logits, samples.labels)
                        loss.backward()
                        for embedding in model.player_embeddings:
                            self.assertGreater(embedding.weight.grad[1].abs().sum().item(), 0)
                            self.assertEqual(embedding.weight.grad[0].abs().sum().item(), 0)
                        if variant != "bias":
                            self.assertGreater(
                                model.context_projection[0].weight.grad.abs().sum().item(), 0,
                            )
                        if variant == "both":
                            self.assertGreater(model.player_bias.weight.grad[1].abs().sum().item(), 0)

    def test_bias_is_one_scalar_per_player(self):
        model = self.make_model("bias", 64, "meanmax").eval()
        samples = self.samples.with_player_indices(model.player_to_idx)
        indices = torch.arange(3)
        before = model._batch_logits(samples, indices, "cpu")
        with torch.no_grad():
            model.player_embedding.weight[1, 0] = 1.5
        after = model._batch_logits(samples, indices, "cpu")
        torch.testing.assert_close(after - before, torch.tensor([1.5, 0.0, 0.0]))

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            PersonalizedBlunderPredictor(self.maia, ["a"], embedding_dim=0)

    def test_multiple_biases_sum_to_one_player_offset(self):
        model = self.make_model("bias", 64, "meanmax", num_embeddings=3).eval()
        samples = self.samples.with_player_indices(model.player_to_idx)
        indices = torch.arange(3)
        before = model._batch_logits(samples, indices, "cpu")
        with torch.no_grad():
            for embedding, value in zip(model.player_embeddings, (0.25, 0.5, 0.75)):
                embedding.weight[1, 0] = value
        after = model._batch_logits(samples, indices, "cpu")
        torch.testing.assert_close(after - before, torch.tensor([1.5, 0.0, 0.0]))

    def test_unknown_player_has_no_personalization_even_with_nonzero_padding(self):
        for variant in ("bias", "interaction", "both"):
            with self.subTest(variant=variant):
                model = self.make_model(variant, 8, "mean", num_embeddings=3).eval()
                samples = self.samples.with_player_indices(model.player_to_idx)
                indices = torch.arange(3)
                before = model._batch_logits(samples, indices, "cpu")
                with torch.no_grad():
                    for embedding in model.player_embeddings:
                        embedding.weight[0].fill_(10)
                    if variant == "both":
                        model.player_bias.weight[0].fill_(10)
                torch.testing.assert_close(model._batch_logits(samples, indices, "cpu"), before)

    def test_pipeline_saves_variant_and_effective_dimension(self):
        prepared = {split: self.samples for split in ("train", "validation", "test")}
        with tempfile.TemporaryDirectory() as directory:
            for (variant, requested_dim, effective_dim), count in product(
                (("bias", 8, 1), ("both", 32, 32)), (1, 3)
            ):
                with self.subTest(variant=variant, count=count):
                    model = self.make_model(variant, requested_dim, "attention", count)
                    result_dir = Path(directory) / f"{variant}-{count}"
                    result = train_custom_predictor(
                        model, directory, result_dir,
                        epochs=1, prepared_inputs=prepared, batch_size=2,
                        device="cpu", thresholds=(0.5,),
                    )
                    saved = json.loads((result_dir / "metrics.json").read_text())
                    self.assertEqual(result["predictor"], "personalized")
                    self.assertEqual(result["variant"], variant)
                    self.assertEqual(result["requested_embedding_dim"], requested_dim)
                    self.assertEqual(result["embedding_dim"], effective_dim)
                    self.assertEqual(result["num_embeddings"], count)
                    self.assertEqual(saved["num_embeddings"], count)
                    self.assertEqual(saved["total_embedding_dim"], count * effective_dim)
                    self.assertEqual(saved["predictor"], "personalized")
                    self.assertTrue((result_dir / "probe.pt").exists())
                    restored = self.make_model(
                        saved["variant"], saved["requested_embedding_dim"], "attention",
                        saved["num_embeddings"],
                    ).eval()
                    restored.load_state_dict(torch.load(result_dir / "probe.pt", weights_only=True))
                    samples = self.samples.with_player_indices(saved["player_to_idx"])
                    torch.testing.assert_close(
                        restored._batch_logits(samples, torch.arange(3), "cpu"),
                        model._batch_logits(samples, torch.arange(3), "cpu"),
                    )


if __name__ == "__main__":
    unittest.main()
