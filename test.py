import torch

from maia3.uci import parse_args, load_model
from maia3.model_registry import resolve_checkpoint_path

cfg = parse_args([
    "--model", "maia3-5m",
    "--device", "cuda" if torch.cuda.is_available() else "cpu",
])

cfg.checkpoint_path = resolve_checkpoint_path(cfg.model_spec)

model = load_model(cfg)

print(model)

from collections import deque

import chess

from maia3.dataset import (
    tokenize_board,
    get_historical_tokens
)

board = chess.Board()

# Przykładowa sekwencja ruchów
for move in ["e2e4", "e7e5", "g1f3", "b8c6"]:
    board.push_uci(move)

# Historia pozycji
history = deque(maxlen=cfg.history)

replay = chess.Board()
history.append(tokenize_board(replay))

for move in board.move_stack:
    replay.push(move)
    history.append(tokenize_board(replay))

tokens = get_historical_tokens(
    history,
    cfg,
    base=0.0,
    inc=0.0,
    clk_left_before=0.0,
    clk_ponder=0.0
)

tokens = tokens.unsqueeze(0).to(cfg.device)

self_elo = torch.tensor([1500], device=cfg.device)
oppo_elo = torch.tensor([1500], device=cfg.device)

with torch.no_grad():
    move_logits, value_logits, ponder = model(
        tokens,
        self_elo,
        oppo_elo
    )

print("Move logits:", move_logits.shape)
print("Value logits:", value_logits.shape)

activations = {}

def save_activation(module, inputs, output):
    activations["layer"] = output.detach().cpu()

# Wybrana warstwa
layer = model.transformer.layers[2]

# Rejestracja hooka
handle = layer.register_forward_hook(save_activation)

with torch.no_grad():
    move_logits, value_logits, ponder = model(
        tokens,
        self_elo,
        oppo_elo
    )

handle.remove()

x = activations["layer"]

print("Activation shape:", x.shape)