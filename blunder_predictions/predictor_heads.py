"""Small trainable heads on frozen MAIA square activations.

These are adaptations, not reproductions; see ARCHITECTURE_EXPERIMENTS.md.
All spatial encoders preserve the 64-square order and run BEFORE pooling.
"""

import torch
from torch import Tensor, nn


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)


def make_classifier(input_dim, hidden_dim, dropout, architecture, depth):
    """Keep the old MLP's ordering and state_dict keys exactly by default."""
    if architecture == "residual_mlp":
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            *(ResidualMLPBlock(hidden_dim, dropout or 0.0) for _ in range(depth)),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1),
        )
    layers = [nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
    if dropout is not None:
        layers.append(nn.Dropout(dropout))
    layers.extend((nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU()))
    if dropout is not None:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(hidden_dim // 2, 1))


class GatedAttentionPooling(nn.Module):
    """Ilse et al. (ICML 2018), Eq. 9; weights are NOT causal explanations."""
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.value = nn.Linear(dim, hidden_dim)
        self.gate = nn.Linear(dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        scores = self.score(torch.tanh(self.value(x)) * torch.sigmoid(self.gate(x)))
        return (x * scores.softmax(dim=1)).sum(dim=1)


class ResidualConvBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        # Per-example normalization also works for a final batch of size one.
        self.branch = nn.Sequential(
            nn.GroupNorm(1, dim), nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
            nn.Dropout(dropout), nn.GroupNorm(1, dim),
            nn.Conv2d(dim, dim, 3, padding=1), nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)


class SquareEncoder(nn.Module):
    """A compact CNN/Transformer adapter, independent of player identity.

MAIA tokenize_board indexes squares a1, b1, ..., h8 after side-to-move
mirroring. Reshape therefore gives [rank, file], not an arbitrary 1D grid.
The Transformer uses absolute square embeddings, not Chessformer's GAB.
"""
    def __init__(self, input_dim, dim, architecture, depth, heads, dropout):
        super().__init__()
        self.architecture = architecture
        self.input_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Linear(input_dim, dim)
        if architecture == "token_projection":
            self.layers = nn.Identity()
        elif architecture == "cnn":
            self.layers = nn.Sequential(
                *(ResidualConvBlock(dim, dropout) for _ in range(depth))
            )
        elif architecture == "transformer":
            if dim % heads:
                raise ValueError("token_dim must be divisible by attention_heads")
            self.square_embedding = nn.Parameter(torch.empty(1, 64, dim))
            nn.init.normal_(self.square_embedding, std=0.02)
            # Construct separately: TransformerEncoder clones identical initial weights.
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    dim, heads, dim_feedforward=2 * dim, dropout=dropout,
                    activation="gelu", batch_first=True, norm_first=True,
                ) for _ in range(depth)
            ])
        else:
            raise ValueError(f"Unknown square encoder: {architecture}")
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1] != 64:
            raise ValueError("Spatial heads require [batch, 64, features] activations")
        x = self.projection(self.input_norm(x))
        if self.architecture == "cnn":
            x = x.transpose(1, 2).reshape(x.shape[0], -1, 8, 8)
            x = self.layers(x).flatten(2).transpose(1, 2)
        elif self.architecture == "transformer":
            x = x + self.square_embedding
            for layer in self.layers:
                x = layer(x)
        return self.output_norm(x)
