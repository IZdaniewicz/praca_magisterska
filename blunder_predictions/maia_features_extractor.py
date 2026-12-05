import torch
import torch.nn as nn


class MaiaFeatureExtractor(nn.Module):
    def __init__(
        self,
        maia,
        n_layers=7,
        mixed_precision=False
    ):
        super().__init__()

        self.maia = maia
        self.n_layers = n_layers
        self.mixed_precision = mixed_precision
        self.fixed_elo = 1500

        self.maia.requires_grad_(False)
        self.maia.eval()

    def train(self, mode=True):
        super().train(mode)
        self.maia.eval()
        return self

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Checkpoints written by the earlier DataParallel wrapper.
        old_prefix = prefix + "module."
        for key in list(state_dict):
            if key.startswith(old_prefix):
                state_dict[prefix + key[len(old_prefix):]] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args)

    @torch.no_grad()
    def forward(self, tokens, self_elos, oppo_elos):

        with torch.autocast(
            device_type=tokens.device.type,
            dtype=torch.float16,
            enabled=(
                self.mixed_precision
                and tokens.is_cuda
            )
        ):
            cfg = self.maia.cfg

            n_features = 12 * cfg.history

            if cfg.include_time_info:
                n_features += 3

            tokens = tokens[:, :, :n_features]

            self_emb = self.maia.interpolate_elo(torch.full_like(self_elos, self.fixed_elo))
            oppo_emb = self.maia.interpolate_elo(torch.full_like(oppo_elos, self.fixed_elo))

            self_emb = self_emb.unsqueeze(1).expand(-1, 64, -1)
            oppo_emb = oppo_emb.unsqueeze(1).expand(-1, 64, -1)

            x = torch.cat(
                [tokens, self_emb, oppo_emb],
                dim=-1
            )

            x = self.maia.token_projection(x)

            if hasattr(self.maia, "abs_pe"):
                x = self.maia.abs_pe(x)

            for layer in self.maia.transformer.layers[:self.n_layers]:
                x = layer(x)

        return x.float()

class ParallelMaiaFeatureExtractor(nn.DataParallel):

    @property
    def maia(self):
        return self.module.maia

    @property
    def n_layers(self):
        return self.module.n_layers
