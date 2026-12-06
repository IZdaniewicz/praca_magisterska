import torch
import torch.nn as nn

class MaiaFeatureExtractor(nn.Module):
    def __init__(self, maia, n_layers=7, fixed_elo=None):
        super().__init__()

        self.maia = maia
        self.n_layers = n_layers
        self.fixed_elo = fixed_elo

        for param in self.maia.parameters():
            param.requires_grad_(False)

        self.maia.eval()

    def train(self, mode=True):
        super().train(mode)

        # Backbone zawsze w trybie eval
        self.maia.eval()
        return self

    def forward(self, tokens, self_elos, oppo_elos):
        with torch.no_grad():

            cfg = self.maia.cfg

            # 1. Tokeny wejściowe
            n_features = 12 * cfg.history
            if cfg.include_time_info:
                n_features += 3

            tokens = tokens[:, :, :n_features]

            # Optional controlled ablation; raw Elo metadata remains unchanged.
            if self.fixed_elo is not None:
                self_elos = torch.full_like(self_elos, self.fixed_elo, dtype=torch.float32)
                oppo_elos = torch.full_like(oppo_elos, self.fixed_elo, dtype=torch.float32)

            # 2. Embedding ELO
            self_emb = self.maia.interpolate_elo(self_elos)
            oppo_emb = self.maia.interpolate_elo(oppo_elos)

            self_emb = self_emb.unsqueeze(1).expand(-1, 64, -1)
            oppo_emb = oppo_emb.unsqueeze(1).expand(-1, 64, -1)

            # 3. Połączenie cech
            x = torch.cat(
                [tokens, self_emb, oppo_emb],
                dim=-1
            )

            # 4. Projekcja tokenów
            x = self.maia.token_projection(x)

            # 5. Positional encoding
            if hasattr(self.maia, "abs_pe"):
                x = self.maia.abs_pe(x)

            # 6. Tylko wybrane warstwy
            for layer in self.maia.transformer.layers[:self.n_layers]:
                x = layer(x)

            return x