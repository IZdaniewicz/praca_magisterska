"""CPU regression checks for all player tables and checkpoint compatibility."""

import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from blunder_predictions.blunder_predictor import (
    CustomBlunderPredictorWithEmbeddings, PersonalizedBlunderPredictor,
)
from blunder_predictions.blunder_predictor_pipelines import train_custom_predictor
from blunder_predictions.test_personalized_predictor import DummyBackbone, DummyMaia, make_inputs


class MultiEmbeddingPredictorTests(unittest.TestCase):
    def setUp(self):
        previous_num_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_num_threads)
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.samples = make_inputs()

    def make_model(self, count=1, dim=8, pooling="mean"):
        maia = DummyMaia()
        model = CustomBlunderPredictorWithEmbeddings(
            maia, ["b", "a", "a"], embedding_dim=dim,
            num_embeddings=count, pooling_method=pooling,
        )
        model.backbone = DummyBackbone(maia)
        return model

    def test_all_tables_train_and_cached_forward_matches_direct_forward(self):
        for count in (1, 2, 4):
            for pooling in ("mean", "meanmax", "attention"):
                with self.subTest(count=count, pooling=pooling):
                    model = self.make_model(count, pooling=pooling).eval()
                    samples = self.samples.with_player_indices(model.player_to_idx)
                    self.assertEqual(samples.player_indices.tolist(), [1, 2, 0])
                    params = model.trainable_parameters()
                    self.assertEqual(len(params), len({id(p) for p in params}))
                    self.assertEqual(
                        {id(p) for p in params},
                        {id(p) for p in model.parameters() if p.requires_grad},
                    )
                    indices = torch.arange(len(samples))
                    logits = model(
                        samples.tokens, samples.player_elos, samples.opponent_elos,
                        samples.player_indices, samples.plys, samples.time_controls,
                        samples.clock_seconds,
                    )
                    cached = samples.with_features(samples.tokens, indices)
                    self.assertEqual(logits.shape, (3,))
                    torch.testing.assert_close(logits, model._batch_logits(samples, indices, "cpu"))
                    torch.testing.assert_close(logits, model._batch_logits(cached, indices, "cpu"))

                    before = [e.weight.detach().clone() for e in model.player_embeddings]
                    optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
                    F.binary_cross_entropy_with_logits(logits, samples.labels).backward()
                    for embedding in model.player_embeddings:
                        self.assertGreater(embedding.weight.grad[1:].abs().sum().item(), 0)
                        self.assertEqual(embedding.weight.grad[0].abs().sum().item(), 0)
                    optimizer.step()
                    for old, embedding in zip(before, model.player_embeddings):
                        self.assertFalse(torch.equal(old[1:], embedding.weight[1:]))
                        torch.testing.assert_close(embedding.weight[0], torch.zeros(8))

    def test_unknown_player_vectors_are_zero_even_with_nonzero_padding(self):
        model = self.make_model(3).eval()
        samples = self.samples.with_player_indices(model.player_to_idx)
        indices = torch.arange(len(samples))
        before = model._batch_logits(samples, indices, "cpu")
        with torch.no_grad():
            for embedding in model.player_embeddings:
                embedding.weight[0].fill_(10)
        torch.testing.assert_close(model._batch_logits(samples, indices, "cpu"), before)
        torch.testing.assert_close(model.embed_players(torch.tensor([0])), torch.zeros(1, 24))

    def test_registered_tables_follow_dtype_and_survive_checkpoint_roundtrip(self):
        for count in (1, 3):
            with self.subTest(count=count):
                model = self.make_model(count).to(dtype=torch.float64)
                for embedding in model.player_embeddings:
                    self.assertEqual(embedding.weight.dtype, torch.float64)
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                buffer.seek(0)
                state = torch.load(buffer, weights_only=True)
                embedding_keys = [key for key in state if "embedding" in key]
                self.assertEqual(len(embedding_keys), count)
                self.assertIn("player_embedding.weight", embedding_keys)
                restored = self.make_model(count).double()
                restored.load_state_dict(state, strict=True)
                for original, loaded in zip(model.player_embeddings, restored.player_embeddings):
                    torch.testing.assert_close(original.weight, loaded.weight)

    def test_concatenation_equals_one_wider_embedding(self):
        multiple = self.make_model(count=4, dim=8).eval()
        single = self.make_model(count=1, dim=32).eval()
        single.head.load_state_dict(multiple.head.state_dict())
        with torch.no_grad():
            single.player_embedding.weight.copy_(torch.cat([
                embedding.weight for embedding in multiple.player_embeddings
            ], dim=-1))
        samples = self.samples.with_player_indices(multiple.player_to_idx)
        indices = torch.arange(len(samples))
        torch.testing.assert_close(
            multiple._batch_logits(samples, indices, "cpu"),
            single._batch_logits(samples, indices, "cpu"),
        )

    def test_invalid_dimensions_counts_and_missing_players(self):
        for cls in (CustomBlunderPredictorWithEmbeddings, PersonalizedBlunderPredictor):
            for name in ("embedding_dim", "num_embeddings"):
                for value in (0, -1, 1.5, True, None, "2"):
                    with self.subTest(cls=cls.__name__, name=name, value=value):
                        with self.assertRaisesRegex(ValueError, name):
                            cls(DummyMaia(), ["a"], **{name: value})
        model = self.make_model(3)
        with self.assertRaisesRegex(ValueError, "Brak indeksów"):
            model._batch_logits(self.samples, torch.arange(3), "cpu")

    def test_pipeline_saves_all_tables_and_embedding_configuration(self):
        model = self.make_model(3)
        prepared = {split: self.samples for split in ("train", "validation", "test")}
        with tempfile.TemporaryDirectory() as directory:
            result = train_custom_predictor(
                model, directory, directory, epochs=1, prepared_inputs=prepared,
                batch_size=2, device="cpu",
            )
            saved = json.loads((Path(directory) / "metrics.json").read_text())
            self.assertEqual(saved["predictor"], "with_embeddings")
            self.assertEqual(saved["num_embeddings"], 3)
            self.assertEqual(saved["embedding_dim"], 8)
            self.assertEqual(saved["total_embedding_dim"], 24)
            self.assertEqual(result["num_embeddings"], 3)
            restored = self.make_model(saved["num_embeddings"], saved["embedding_dim"]).eval()
            restored.load_state_dict(torch.load(Path(directory) / "probe.pt", weights_only=True))
            samples = self.samples.with_player_indices(saved["player_to_idx"])
            torch.testing.assert_close(
                restored._batch_logits(samples, torch.arange(3), "cpu"),
                model._batch_logits(samples, torch.arange(3), "cpu"),
            )


if __name__ == "__main__":
    unittest.main()
