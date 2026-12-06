import json
import hashlib
import pickle
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile


import torch
from torch import Tensor, nn

from blunder_predictions.blunder_predictor import (
    CustomBlunderPredictor, CustomBlunderPredictorWithEmbeddings,
    PersonalizedBlunderPredictor,
)
from blunder_predictions.blunder_predictor_pipelines import read_manifest, train_custom_predictor, log, get_model, configure_logger,save_checkpoint,shared_print, prepare_splits, product
from blunder_predictions.blunder_predictor_inputs import BlunderPredictorInput
from blunder_predictions.board_cache import BoardTokenCache
from blunder_predictions.cuda_training import fit_training_batch, training_device
from blunder_predictions.feature_cache import prepare_features
from blunder_predictions.maia_features_extractor import MaiaFeatureExtractor
from blunder_predictions.positions_sampler import load_samples, read_manifest
from blunder_predictions.stockfish_helper import DEFAULT_DEPTH, DEFAULT_CPL, DEFAULT_THREADS, get_shared_engine
from paths_config.paths import STOCKFISH_PATH
from blunder_predictions.blunder_predictor import RokachBlunderPredictor

random.seed(313151)

configure_logger("06122026")
device = "cuda:1" if torch.cuda.is_available() else "cpu"

# %%
from pathlib import Path


maia = get_model("maia3-23m", device)
log(f"WCZYTANO MODEL MAIA3 - device {device}")

base_dir = Path.cwd()
samples_path = base_dir / Path("blunder_predictions/position_samples/advanced-rapid-2024-01_2024-07")
inputs_cache_dir = base_dir / Path(r"blunder_predictions/input-caches/blunder_predictor_cache0412")
inputs_cache_dir.mkdir(exist_ok=True)

if not samples_path.exists():
    raise ValueError(f"Brak katalogu próbek: {samples_path}")

# %%
inputs = prepare_splits(samples_path, maia.cfg, cache_dir=inputs_cache_dir)
    
labels = torch.cat([x.labels for x in inputs.values()])

positives = len(labels[labels != 0]) / labels.size().numel() 
negatives  = len(labels[labels == 0]) / labels.size().numel() 

print(f"POZYTYWNE -> {positives}  ; NEGATYWNE -> {negatives}")
players = read_manifest(samples_path)["players"]
    
print(f"Ile graczy: {len(players)}")


# %%
thresholds = (
    0.10,
    0.25,
    0.30,
    0.40,
    0.5,
)
    
pos_weights = [
    torch.tensor([6.5], device=device),
    # torch.tensor([8.5], device=device),
    # torch.tensor([positives / negatives], device=device),
    # torch.tensor([positives * 2 / negatives], device=device),
]

linear_hidden_dims = (
    # 256,
    # 512,
    1024,
)

learning_rates = (
    1e-3,
    # 1e-4,
    # 1e-2,
    # 3e-4
)

weight_decays = (
    # 1e-4,
    1e-3,
    # 1e-2
)
dropouts = (
    None,
    # 0.2,
    # 0.4
    # 0.5
)

pooling_methods = (
    "attention",
    # "meanmax"
)
    
embedding_nums = (
    1,
    8,
    32
)

# %%
def write_json(path: Path, value: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".part")
    temporary_path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(path)


# %%


players = sorted(set(inputs["train"].player_ids))
thresholds = tuple(i / 20 for i in range(1, 20))
weight_decay = 1e-4
linear_hidden_dim = 512
pos_weight = torch.tensor([0.85 / 0.15], device=device)
pooling_method = "attention"
summary = []
for learning_rate, dropout in product((1e-3,), (None,)):
    kwargs = dict(
        pos_weight=pos_weight, linear_hidden_dim=linear_hidden_dim,
        learning_rate=learning_rate, dropout=dropout,
        pooling_method=pooling_method,
    )
    factories = (
        # ("simple", lambda: CustomBlunderPredictor(maia, **kwargs)),
        # ("embedding25", lambda: CustomBlunderPredictorWithEmbeddings(
        #     maia, players, embedding_dim=25, **kwargs)),
        # ("rokach_deepfm25", lambda: RokachBlunderPredictor(
        #     maia, players, embedding_dim=25, deep_hidden_dim=32,
        #     deep_layers=1, head_layers=5, **kwargs)),
        ("personalized_bias25", lambda: PersonalizedBlunderPredictor(maia, players, "bias", embedding_dim=25, **kwargs)),
        ("personalized_interaction25", lambda: PersonalizedBlunderPredictor(maia, players, "interaction", embedding_dim=25, **kwargs)),
        ("personalized_both25", lambda: PersonalizedBlunderPredictor(maia, players, "both", embedding_dim=25, **kwargs)),

    )
    for name, factory in factories:
        experiment_id = (
            f"{name}_PW-{pos_weight.item():.4g}_LHD-{linear_hidden_dim}"
            f"_LR-{learning_rate}_WD-{weight_decay}_DROPOUT-{dropout}"
            f"_PM-{pooling_method}"
        )
        result_dir = base_dir / f"dt-06122026_{experiment_id}_predictor_results"
        metrics_path = result_dir / "metrics.json"
        if metrics_path.exists() and (result_dir / "probe.pt").exists():
            result = json.loads(metrics_path.read_text(encoding="utf-8"))
            log(f"SKIP {experiment_id}: wyniki już istnieją")
        else:
            predictor = factory()
            log(f"TRENING {experiment_id}")
            result = train_custom_predictor(
                predictor, samples_path, result_dir,
                prepared_inputs=inputs, epochs=50, patience=5,
                weight_decay=weight_decay, thresholds=thresholds,
                batch_size=4048, device=device,
            )
            del predictor
        summary.append({
            "experiment": experiment_id,
            "predictor": result["predictor"],
            "validation": result["validation"],
            "test": result["test"],
            "threshold": result["threshold"],
            "checkpoint": str(result_dir / "probe.pt"),
        })
        log(f"WYNIKI {experiment_id}: VAL {result['validation']} | TEST {result['test']}")
summary.sort(key=lambda row: row["validation"]["f1"], reverse=True)
write_json(base_dir / "dt-06122026-summary.json", {
    "selection_metric": "validation.f1",
    "experiments": summary,
})