"""MAIA3 based blunder classifiers, with optional learned player embeddings."""

import math
import torch
import time
from torch import Tensor, nn
import torch.nn.functional as F

from .blunder_predictor_inputs import BlunderPredictorInput
from .maia_features_extractor import MaiaFeatureExtractor
from .metrics import MetricAccumulator
from .predictor_heads import GatedAttentionPooling, SquareEncoder, make_classifier

class AttentionPooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.attention = nn.Linear(dim, 1)

    def forward(self, x):
        # x: [B, 64, 256]

        scores = self.attention(x)    # [B, 64, 1]

        weights = torch.softmax(
            scores, dim=1
        )                             # [B, 64, 1]

        pooled = (x * weights).sum(dim=1)
        return pooled


class CustomBlunderPredictor(nn.Module):

    def __init__(
        self,
        maia,
        threshold: float = 0.5,
        pos_weight: Tensor | None = None,
        linear_hidden_dim: int = 128,
        learning_rate: float = 1e-4,
        dropout: float | None = None,
        pooling_method: str = "mean",
        head_architecture: str = "mlp",
        head_depth: int = 2,
        token_dim: int = 64,
        attention_heads: int = 4,
        fixed_backbone_elo: float | None = None,
        ):
        super().__init__()
        self.backbone = MaiaFeatureExtractor(maia, n_layers=7, fixed_elo=fixed_backbone_elo)
        
        self.threshold = threshold
        self.pos_weight = pos_weight
        self.linear_hidden_dim = linear_hidden_dim
        self.learning_rate = learning_rate
        
        if head_architecture not in ("mlp", "residual_mlp", "token_projection", "cnn", "transformer"):
            raise ValueError(f"Unknown head architecture: {head_architecture}")
        if min(head_depth, token_dim, attention_heads) <= 0 or linear_hidden_dim < 2:
            raise ValueError("Head dimensions/depth must be positive; hidden_dim >= 2")
        if dropout is not None and not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.head_architecture = head_architecture
        self.square_encoder = nn.Identity()
        feature_dim = maia.cfg.dim_vit
        if head_architecture in ("token_projection", "cnn", "transformer"):
            self.square_encoder = SquareEncoder(
                feature_dim, token_dim, head_architecture, head_depth,
                attention_heads, dropout or 0.0,
            )
            feature_dim = token_dim
        self.architecture_config = {
            "head_architecture": head_architecture, "head_depth": head_depth,
            "token_dim": token_dim, "attention_heads": attention_heads,
            "linear_hidden_dim": linear_hidden_dim, "dropout": dropout,
            "pooling_method": pooling_method, "backbone_layers": 7,
            "fixed_backbone_elo": fixed_backbone_elo,
        }
        self.pooling_method = pooling_method
        self.attention_pooling = None

        if pooling_method == "mean":
            self.pooled_dim = feature_dim

        elif pooling_method == "meanmax":
            self.pooled_dim = 2 * feature_dim

        elif pooling_method == "attention":
            self.attention_pooling = AttentionPooling(
                feature_dim
            )
            self.pooled_dim = feature_dim
            
        
        elif pooling_method == "gated_attention":
            self.attention_pooling = GatedAttentionPooling(feature_dim, token_dim)
            self.pooled_dim = feature_dim
        else:
            raise ValueError(f"Unknown pooling method: {pooling_method}")

        self.head = make_classifier(
            self.pooled_dim + 4, linear_hidden_dim, dropout, head_architecture, head_depth
        )

    def pool_features(self, activations: Tensor) -> Tensor:
        activations = self.square_encoder(activations)
        if self.pooling_method == "mean":
            return activations.mean(dim=1)

        elif self.pooling_method == "meanmax":
            return torch.cat([
                activations.mean(dim=1),
                activations.amax(dim=1)
            ], dim=-1)

        elif self.pooling_method in ("attention", "gated_attention"):
            return self.attention_pooling(activations)

        raise ValueError(
            f"Nieznana metoda poolingu: {self.pooling_method}"
        )

    @staticmethod
    def move_features(plys: Tensor, time_controls: Tensor, clock_seconds: Tensor) -> Tensor:
        return torch.cat((
            (plys.float() / 100).unsqueeze(-1),
            torch.log1p(time_controls.clamp_min(0)) / 8,
            (torch.log1p(clock_seconds.clamp_min(0)) / 8).unsqueeze(-1),
        ), dim=-1)

    def forward(
        self, tokens: Tensor, self_elos: Tensor,
        oppo_elos: Tensor, plys: Tensor,
        time_controls: Tensor, clock_seconds: Tensor
    ) -> Tensor:

        activations = self.backbone(
            tokens, self_elos, oppo_elos
        )

        features = self.pool_features(activations)

        move_features = self.move_features(
            plys, time_controls, clock_seconds
        )

        return self.head(
            torch.cat((features, move_features), dim=-1)
        ).squeeze(-1)

    def prepare_inputs(self, move_samples, progress_label: str) -> BlunderPredictorInput:
        return BlunderPredictorInput.from_samples(
            self.backbone.maia.cfg, move_samples, progress_label
        )

    def trainable_parameters(self):
        params = list(self.head.parameters()) + list(self.square_encoder.parameters())

        if self.attention_pooling is not None:
            params += list(self.attention_pooling.parameters())

        return params

    def _batch_logits(self, samples: BlunderPredictorInput, indices: Tensor, device: str) -> Tensor:
        return self(
            samples.token_batch(indices, device),
            samples.player_elos[indices].to(device),
            samples.opponent_elos[indices].to(device),
            samples.plys[indices].to(device),
            samples.time_controls[indices].to(device),
            samples.clock_seconds[indices].to(device),
        ).flatten()

    def train_one_epoch(
        self, optimizer, blunder_samples: BlunderPredictorInput,
        epoch: int, batch_size: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> dict:
        
        self.train()
        metrics = MetricAccumulator(threshold=self.threshold, pos_weight=self.pos_weight)
        for indices in torch.randperm(len(blunder_samples.labels)).split(batch_size):
            labels = blunder_samples.labels[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = self._batch_logits(blunder_samples, indices, device)
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight)
            loss.backward()
            optimizer.step()
            metrics.update(logits, labels)
        result = metrics.result()
        print(f"EPOKA {epoch}: {result}", flush=True)
        return result

    def evaluate_predictor(
        self, blunder_samples: BlunderPredictorInput,
        batch_size: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> dict:
        return self.evaluate_predictor_thresholds(
            blunder_samples, (self.threshold,), batch_size=batch_size, device=device
        )[self.threshold]

    def evaluate_predictor_thresholds(
        self, blunder_samples: BlunderPredictorInput, thresholds: tuple[float, ...],
        batch_size: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> dict[float, dict]:
        if not thresholds or any(not 0 <= threshold <= 1 for threshold in thresholds):
            raise ValueError("Progi muszą być prawdopodobieństwami z zakresu [0, 1]")
        self.eval()
        metrics = {
            threshold: MetricAccumulator(threshold=threshold, pos_weight=self.pos_weight)
            for threshold in thresholds
        }
        with torch.inference_mode():
            for indices in torch.arange(len(blunder_samples.labels)).split(batch_size):
                labels = blunder_samples.labels[indices].to(device)
                logits = self._batch_logits(blunder_samples, indices, device)
                for accumulator in metrics.values():
                    accumulator.update(logits, labels)
        return {threshold: accumulator.result() for threshold, accumulator in metrics.items()}


class CustomBlunderPredictorWithEmbeddings(CustomBlunderPredictor):

    def __init__(
        self,
        maia,
        player_ids: list[str],
        embedding_dim: int = 32,
        threshold: float = 0.5,
        pos_weight: Tensor | None = None,
        linear_hidden_dim: int = 128,
        dropout: float | None = None,
        learning_rate: float = 1e-4,
        pooling_method: str = "mean",
        head_architecture: str = "mlp",
        head_depth: int = 2,
        token_dim: int = 64,
        attention_heads: int = 4,
        fixed_backbone_elo: float | None = None,
        ):
        super().__init__(
            maia,
            threshold=threshold,
            pos_weight=pos_weight,
            linear_hidden_dim=linear_hidden_dim,
            learning_rate=learning_rate,
            dropout=dropout,
            pooling_method=pooling_method,
            head_architecture=head_architecture, head_depth=head_depth,
            token_dim=token_dim, attention_heads=attention_heads,
            fixed_backbone_elo=fixed_backbone_elo,
        )
        if not player_ids:
            raise ValueError("Embeddingi wymagają identyfikatorów graczy z treningu")
        self.player_to_idx = {
            player_id: idx + 1 for idx, player_id in enumerate(sorted(set(player_ids)))
        }
        self.player_embedding = nn.Embedding(
            len(self.player_to_idx) + 1, embedding_dim, padding_idx=0
        )
        self.head[0] = nn.Linear(
            self.pooled_dim + embedding_dim + 4,
            linear_hidden_dim
        )

    def forward(
        self,
        tokens: Tensor,
        self_elos: Tensor,
        oppo_elos: Tensor,
        player_indices: Tensor,
        plys: Tensor, time_controls: Tensor, clock_seconds: Tensor,
    ) -> Tensor:
        activations = self.backbone(
            tokens, self_elos, oppo_elos
        )

        features = self.pool_features(activations)
        embeddings = self.player_embedding(player_indices)
        embeddings = embeddings.masked_fill((player_indices == 0).unsqueeze(-1), 0.0)
        move_features = self.move_features(plys, time_controls, clock_seconds)
        return self.head(torch.cat((features, embeddings, move_features), dim=-1)).squeeze(-1)

    def prepare_inputs(self, move_samples, progress_label: str) -> BlunderPredictorInput:
        return super().prepare_inputs(move_samples, progress_label).with_player_indices(
            self.player_to_idx
        )
        
    def trainable_parameters(self):
        return (
            list(super().trainable_parameters())
            + list(self.player_embedding.parameters())
        )
        
    def _batch_logits(self, samples: BlunderPredictorInput, indices: Tensor, device: str) -> Tensor:
        if samples.player_indices is None:
            raise ValueError("Brak indeksów graczy w danych dla modelu z embeddingami")
        return self(
            samples.token_batch(indices, device),
            samples.player_elos[indices].to(device),
            samples.opponent_elos[indices].to(device),
            samples.player_indices[indices].to(device),
            samples.plys[indices].to(device),
            samples.time_controls[indices].to(device),
            samples.clock_seconds[indices].to(device),
        ).flatten()


class PersonalizedBlunderPredictor(
    CustomBlunderPredictorWithEmbeddings
):
    def __init__(
        self,
        maia,
        player_ids: list[str],
        variant: str = "interaction",
        embedding_dim: int = 8,
        **kwargs
    ):
        if variant not in ("bias", "interaction", "both"):
            raise ValueError(f"Unknown variant: {variant}")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        actual_dim = 1 if variant == "bias" else embedding_dim

        super().__init__(
            maia,
            player_ids,
            embedding_dim=actual_dim,
            **kwargs
        )

        self.variant = variant
        self.requested_embedding_dim = embedding_dim

        # Głowica otrzymuje tylko pozycję i metadane.
        # NIE doklejamy embeddingu gracza.
        input_dim = self.pooled_dim + 4

        self.head[0] = nn.Linear(
            input_dim, self.linear_hidden_dim
        )

        if variant == "bias":
            # Jeden uczony bias na gracza, początkowo 0.
            nn.init.zeros_(self.player_embedding.weight)

        else:
            # Projektor pozycji do przestrzeni embeddingów.
            self.context_projection = nn.Sequential(
                nn.Linear(input_dim, embedding_dim),
                nn.Tanh()
            )

            nn.init.normal_(
                self.player_embedding.weight,
                mean=0.0,
                std=0.01
            )

            with torch.no_grad():
                self.player_embedding.weight[0].zero_()

        if variant == "both":
            self.player_bias = nn.Embedding(
                len(self.player_to_idx) + 1,
                1,
                padding_idx=0
            )
            nn.init.zeros_(self.player_bias.weight)

    def forward(
        self,
        tokens: Tensor,
        self_elos: Tensor,
        oppo_elos: Tensor,
        player_indices: Tensor,
        plys: Tensor,
        time_controls: Tensor,
        clock_seconds: Tensor
    ) -> Tensor:

        activations = self.backbone(
            tokens, self_elos, oppo_elos
        )

        features = self.pool_features(activations)

        move_features = self.move_features(
            plys, time_controls, clock_seconds
        )

        x = torch.cat(
            (features, move_features), dim=-1
        )

        # Ogólna predykcja niezależna od ID gracza
        base_logits = self.head(x).squeeze(-1)

        if self.variant == "bias":
            bias = self.player_embedding(
                player_indices
            ).squeeze(-1)

            return base_logits + bias

        # Interakcja pozycja × gracz
        context = self.context_projection(x)
        player_emb = self.player_embedding(
            player_indices
        )

        interaction = (
            (context * player_emb).sum(dim=-1)
            / math.sqrt(player_emb.shape[-1])
        )

        if self.variant == "interaction":
            return base_logits + interaction

        # Wariant łączony
        bias = self.player_bias(
            player_indices
        ).squeeze(-1)

        return base_logits + bias + interaction

    def trainable_parameters(self):
        params = list(super().trainable_parameters())

        if self.variant != "bias":
            params += list(
                self.context_projection.parameters()
            )

        if self.variant == "both":
            params += list(
                self.player_bias.parameters()
            )

        return params


class RokachBlunderPredictor(CustomBlunderPredictorWithEmbeddings):
    """DeepFM-inspired MAIA3 adaptation of Rokach & Shapira (2026).

    https://doi.org/10.1007/s10489-026-07131-2, section 3.1.
    Two independently learned player embeddings; a deep branch and a
    scalar player-board dot product are fused by a nonlinear head.
    Uses pooled frozen MAIA activations instead of the original CrazyAra CNN.
    Returns logits, not probabilities, for the existing BCEWithLogitsLoss.
    """

    def __init__(
        self, maia, player_ids: list[str], embedding_dim: int = 25,
        board_hidden_dim: int = 500, deep_hidden_dim: int = 64,
        deep_layers: int = 2, head_layers: int = 4,
        linear_hidden_dim: int = 256, dropout: float | None = None,
        **kwargs,
    ):
        if kwargs.get("head_architecture") == "residual_mlp":
            raise ValueError("Rokach has its own fusion MLP; use mlp or a square encoder")
        if min(embedding_dim, board_hidden_dim, deep_hidden_dim,
               deep_layers, head_layers, linear_hidden_dim) <= 0:
            raise ValueError("Dimensions and layer counts must be positive")
        super().__init__(
            maia, player_ids, embedding_dim=embedding_dim,
            linear_hidden_dim=linear_hidden_dim, dropout=dropout, **kwargs,
        )
        self.factor_embedding = nn.Embedding(
            len(self.player_to_idx) + 1, embedding_dim, padding_idx=0
        )
        self.board_projection = nn.Sequential(
            nn.Linear(self.pooled_dim, board_hidden_dim), nn.ReLU()
        )
        self.factor_projection = nn.Sequential(
            nn.Linear(self.pooled_dim, embedding_dim), nn.ReLU()
        )
        # Four existing move features plus two explicit Elo features.
        self.deep_branch = self._mlp(
            board_hidden_dim + embedding_dim + 6,
            deep_hidden_dim, deep_layers, dropout,
        )
        self.head = nn.Sequential(
            self._mlp(deep_hidden_dim + 1, linear_hidden_dim, head_layers, dropout),
            nn.Linear(linear_hidden_dim, 1),
        )
        self.architecture_config = {
            **self.architecture_config,
            "fusion_head": "rokach_deepfm",
            "embedding_dim": embedding_dim,
            "board_hidden_dim": board_hidden_dim,
            "deep_hidden_dim": deep_hidden_dim,
            "deep_layers": deep_layers,
            "linear_hidden_dim": linear_hidden_dim,
            "head_layers": head_layers,
            "dropout": dropout,
            "pooling_method": self.pooling_method,
        }

    @staticmethod
    def _mlp(input_dim, hidden_dim, layers, dropout):
        modules = []
        for _ in range(layers):
            modules.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU()))
            if dropout is not None:
                modules.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        return nn.Sequential(*modules)

    def forward(
        self, tokens: Tensor, self_elos: Tensor, oppo_elos: Tensor,
        player_indices: Tensor, plys: Tensor, time_controls: Tensor,
        clock_seconds: Tensor,
    ) -> Tensor:
        board = self.pool_features(self.backbone(tokens, self_elos, oppo_elos))
        unknown = (player_indices == 0).unsqueeze(-1)
        deep_player = self.player_embedding(player_indices).masked_fill(unknown, 0.0)
        factor_player = self.factor_embedding(player_indices).masked_fill(unknown, 0.0)
        # Fixed scaling avoids fitting preprocessing on validation/test.
        elo_features = torch.stack(
            ((self_elos.float() - 1500) / 400,
             (oppo_elos.float() - 1500) / 400), dim=-1,
        )
        metadata = self.move_features(plys, time_controls, clock_seconds)
        deep = self.deep_branch(torch.cat(
            (self.board_projection(board), deep_player, metadata, elo_features), dim=-1
        ))
        factor = (self.factor_projection(board) * factor_player).sum(dim=-1, keepdim=True)
        return self.head(torch.cat((deep, factor), dim=-1)).squeeze(-1)

    def trainable_parameters(self):
        return (
            list(super().trainable_parameters())
            + list(self.factor_embedding.parameters())
            + list(self.board_projection.parameters())
            + list(self.factor_projection.parameters())
            + list(self.deep_branch.parameters())
        )
