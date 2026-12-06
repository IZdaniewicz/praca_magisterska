"""Matched head comparison; run --help / --dry-run before launching training."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch


ARCHITECTURES = {
    "baseline": {"head_architecture": "mlp", "pooling_method": "attention"},
    "residual_mlp": {"head_architecture": "residual_mlp", "pooling_method": "attention"},
    "gated_attention": {"head_architecture": "mlp", "pooling_method": "gated_attention"},
    "token_projection": {"head_architecture": "token_projection", "pooling_method": "attention"},
    "cnn": {"head_architecture": "cnn", "pooling_method": "attention"},
    "transformer": {"head_architecture": "transformer", "pooling_method": "attention"},
}
FAMILIES = ("simple", "embedding", "personalized")
ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=ROOT / "blunder_predictions/position_samples/advanced-rapid-2024-01_2024-07")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "blunder_predictions/input-caches/architecture-06122026")
    parser.add_argument("--output", type=Path, default=ROOT / "dt-06122026-architectures")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=["simple", "embedding"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[313151])
    elo = parser.add_mutually_exclusive_group()
    elo.add_argument("--fixed-backbone-elo", type=float, default=1500.0,
                     help="default: 1500 for both players in the frozen backbone")
    elo.add_argument("--actual-backbone-elo", dest="fixed_backbone_elo",
                     action="store_const", const=None, help="Separate actual-Elo ablation")
    parser.add_argument("--batch-size", type=int, default=4048)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dry-run", action="store_true", help="Print configs without loading data/model")
    return parser


def experiment_specs(args):
    """The active bottom cell of sandbox.py supplies all training defaults."""
    for seed in args.seeds:
        for architecture in args.architectures:
            for family in args.families:
                yield {
                    "seed": seed, "family": family, "name": architecture,
                    "model": "maia3-23m", "embedding_dim": 25,
                    "predictor_kwargs": {
                        **ARCHITECTURES[architecture], "linear_hidden_dim": 512,
                        "dropout": None, "learning_rate": args.learning_rate,
                        "head_depth": 2, "token_dim": 64, "attention_heads": 4,
                        "fixed_backbone_elo": args.fixed_backbone_elo,
                    },
                    "pos_weight": 0.85 / 0.15,
                    "training": {
                        "epochs": args.epochs, "patience": args.patience,
                        "weight_decay": 1e-4, "batch_size": args.batch_size,
                        "thresholds": [i / 20 for i in range(1, 20)],
                    },
                }


def build_predictor(maia, players, spec, device):
    from blunder_predictions.blunder_predictor import (
        CustomBlunderPredictor, CustomBlunderPredictorWithEmbeddings,
        PersonalizedBlunderPredictor,
    )
    kwargs = dict(spec["predictor_kwargs"],
                  pos_weight=torch.tensor([spec["pos_weight"]], device=device))
    if spec["family"] == "simple":
        return CustomBlunderPredictor(maia, **kwargs)
    kwargs["embedding_dim"] = spec["embedding_dim"]
    if spec["family"] == "embedding":
        return CustomBlunderPredictorWithEmbeddings(maia, players, **kwargs)
    if spec["family"] == "personalized":
        return PersonalizedBlunderPredictor(maia, players, variant="both", **kwargs)
    raise ValueError(f"Unknown family: {spec['family']}")


def content_digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if min(args.batch_size, args.epochs, args.patience) <= 0 or args.learning_rate <= 0:
        parser.error("batch-size, epochs, patience and learning-rate must be positive")
    specs = list(experiment_specs(args))
    if args.dry_run:
        print(json.dumps({"runs": len(specs), "experiments": specs}, indent=2))
        return

    from blunder_predictions.blunder_predictor_pipelines import (
        configure_logger, get_model, log, prepare_splits, train_custom_predictor, write_json,
    )
    data_files = [args.samples / name for name in
                  ("manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl")]
    for path in data_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing sample file: {path}; set --samples")
    if args.device.startswith("cuda"):
        device_index = torch.device(args.device).index or 0
        if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
            parser.error(f"Unavailable device: {args.device}")
    configure_logger("06122026-architectures")
    maia = get_model("maia3-23m", args.device)
    inputs = prepare_splits(args.samples, maia.cfg, cache_dir=args.cache_dir)
    players = sorted(set(inputs["train"].player_ids))
    args.output.mkdir(parents=True, exist_ok=True)
    data_hash = content_digest(data_files)
    # Do not silently reuse a run after either the dataset or implementation changes.
    code_hash = content_digest([Path(__file__), ROOT / "pyproject.toml"] +
                               sorted((ROOT / "blunder_predictions").glob("*.py")))
    summary = []
    for spec in specs:
        config = dict(spec, data_sha256=data_hash, code_sha256=code_hash,
                      samples=str(args.samples.resolve()), torch_version=torch.__version__,
                      device=args.device)
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        run_name = f"{spec['name']}_{spec['family']}_seed-{spec['seed']}_{key}"
        directory = args.output / run_name
        directory.mkdir(parents=True, exist_ok=True)
        metrics_path = directory / "metrics.json"
        config_path = directory / "experiment.json"
        complete = (metrics_path.is_file() and (directory / "probe.pt").is_file()
                    and config_path.is_file()
                    and json.loads(config_path.read_text()) == config)
        if complete:
            result = json.loads(metrics_path.read_text())
            log(f"SKIP {run_name}")
        else:
            random.seed(spec["seed"])
            torch.manual_seed(spec["seed"])
            predictor = build_predictor(maia, players, spec, args.device)
            # Reset after construction so all heads see the same batch ordering.
            torch.manual_seed(spec["seed"])
            write_json(config_path, config)
            # An interrupted rerun must never leave an older completed metrics file.
            metrics_path.unlink(missing_ok=True)
            log(f"TRAIN {run_name}, parameters={sum(p.numel() for p in predictor.trainable_parameters())}")
            result = train_custom_predictor(
                predictor, args.samples, directory, prepared_inputs=inputs,
                device=args.device, **spec["training"],
            )
            del predictor
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        summary.append({
            "experiment": run_name, "architecture": spec["name"],
            "family": spec["family"], "seed": spec["seed"],
            "validation": result["validation"], "test": result["test"],
            "threshold": result["threshold"],
            "trainable_parameters": result["trainable_parameters"],
            "checkpoint": str(directory / "probe.pt"),
        })
        summary.sort(key=lambda row: row["validation"]["f1"], reverse=True)
        write_json(args.output / "summary.json", {
            "selection_metric": "validation.f1", "checkpoint_metric": "validation.loss",
            "experiments": summary,
        })
        log(f"DONE {run_name}: VAL {result['validation']} | TEST {result['test']}")


if __name__ == "__main__":
    main()
