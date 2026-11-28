"""Small MAIA3 inference and activation-hook example."""

from collections import deque

import chess
import torch

from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.model_registry import resolve_checkpoint_path
from maia3.uci import load_model, parse_args


def main() -> None:
    cfg = parse_args([
        "--model", "maia3-5m",
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
    ])
    cfg.checkpoint_path = resolve_checkpoint_path(cfg.model_spec)
    model = load_model(cfg).eval()
    print(model)

    board = chess.Board()
    for move in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(move)

    history = deque(maxlen=cfg.history)
    replay = chess.Board()
    history.append(tokenize_board(replay))
    for move in board.move_stack:
        replay.push(move)
        history.append(tokenize_board(replay))

    tokens = get_historical_tokens(
        history, cfg, base=0.0, inc=0.0,
        clk_left_before=0.0, clk_ponder=0.0,
    ).unsqueeze(0).to(cfg.device)
    self_elo = torch.tensor([1500], device=cfg.device)
    oppo_elo = torch.tensor([1500], device=cfg.device)

    with torch.inference_mode():
        move_logits, value_logits, _ = model(tokens, self_elo, oppo_elo)
    print("Move logits:", move_logits.shape)
    print("Value logits:", value_logits.shape)

    activations = {}

    def save_activation(module, inputs, output):
        activations["layer"] = output.detach().cpu()

    layer = model.transformer.layers[2]
    handle = layer.register_forward_hook(save_activation)
    try:
        with torch.inference_mode():
            model(tokens, self_elo, oppo_elo)
    finally:
        handle.remove()

    print("Activation shape:", activations["layer"].shape)


if __name__ == "__main__":
    main()
