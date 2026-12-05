"""Uruchom z katalogu projektu: python -m blunder_predictions.advanced_sampler_prepare"""

from datetime import date
from pathlib import Path

from blunder_predictions.positions_sampler_v2 import SamplingConfig, main as run_sampler


CONFIG = SamplingConfig(
    mode="advanced", speed="Rapid", min_elo=800, max_elo=1600, target_players=250,
    train_moves=700, validation_moves=300, test_moves=300,
    train_start=date(2024, 1, 1), train_end=date(2024, 5, 31),
    eval_start=date(2024, 6, 1), eval_end=date(2024, 7, 31),
    min_ply=6, min_clock_seconds=10,
)
OUTPUT = Path("/mnt/data/injectmyrepo/lichess_data") / "advanced-rapid-2024-01_2024-07"


if __name__ == "__main__":
    run_sampler(CONFIG, OUTPUT)
