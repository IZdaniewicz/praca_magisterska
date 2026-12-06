
import json
import hashlib
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import torch
from torch import Tensor, nn

from blunder_predictions.blunder_predictor import (
    CustomBlunderPredictor, CustomBlunderPredictorWithEmbeddings,
    PersonalizedBlunderPredictor, RokachBlunderPredictor,
)
from blunder_predictions.blunder_predictor_inputs import BlunderPredictorInput
from blunder_predictions.board_cache import BoardTokenCache
from blunder_predictions.cuda_training import fit_training_batch, training_device
from blunder_predictions.feature_cache import prepare_features
from blunder_predictions.maia_features_extractor import MaiaFeatureExtractor
from blunder_predictions.positions_sampler import load_samples, read_manifest
from blunder_predictions.stockfish_helper import DEFAULT_DEPTH, DEFAULT_CPL, DEFAULT_THREADS, get_shared_engine
from paths_config.paths import STOCKFISH_PATH

def shared_print(txt:str, targets: list):
    print(txt, flush=True)
    for target in targets:
        print(txt,file=target, flush=True)
    
logger = None


def configure_logger(experiment_date: str) -> None:
    global logger
    if logger is not None:
        logger.close()
    logger = open(
        Path(__file__).resolve().parent / f"{experiment_date}-experiments-logger.txt",
        mode="a", encoding="utf-8",
    )


def log(txt: str) -> None:
    shared_print(txt, [logger] if logger is not None else [])


def save_checkpoint(path: Path, model: nn.Module) -> None:
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    temporary_path = path.with_suffix(".pt.part")
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".part")
    temporary_path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(path)



def cache_directory(data_dir, cache_dir):
    return Path(cache_dir) if cache_dir is not None else Path(data_dir).resolve().parent / ".blunder_cache"


def _split_identity(path, signature):
    digest = signature.copy()
    count, tail = 0, b""
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
            count += block.count(b"\n")
            tail = block[-1:]
    return digest.hexdigest(), count + int(bool(tail) and tail != b"\n")


def prepare_splits(data_dir: str | Path, cfg, cache_dir: str | Path | None = None) -> dict[str, BlunderPredictorInput]:
    data_dir = Path(data_dir)
    root = cache_directory(data_dir, cache_dir)
    boards = BoardTokenCache(root)
    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest = data_dir / "manifest.json"
    binary = STOCKFISH_PATH.stat() if STOCKFISH_PATH.is_file() else None
    signature = hashlib.sha256(json.dumps((
        "packed-maia-input-v2", cfg.history, cfg.include_time_info,
        DEFAULT_DEPTH, DEFAULT_CPL, DEFAULT_THREADS, str(STOCKFISH_PATH),
        (binary.st_size, binary.st_mtime_ns) if binary else None,
    )).encode())
    if manifest.is_file():
        signature.update(manifest.read_bytes())
    prepared = {}
    for split in ("train", "validation", "test"):
        key, count = _split_identity(data_dir / f"{split}.jsonl", signature)
        path = splits_dir / f"{split}-{key}.pt"
        if path.is_file():
            try:
                payload = torch.load(path, map_location="cpu", weights_only=True)
                values = BlunderPredictorInput(**payload)
                n = len(values)
                if (not n or n != count or values.stored_tokens.shape != (n, 64)
                        or values.stored_tokens.dtype != torch.uint8 or values.history != cfg.history
                        or values.include_time_info != cfg.include_time_info
                        or (cfg.include_time_info and getattr(values.token_times, "shape", None) != (n, 3))
                        or any(len(payload[field]) != n for field in _ROW_FIELDS)):
                    raise ValueError("niezgodne wymiary")
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, EOFError,
                    IndexError, BadZipFile, pickle.UnpicklingError) as error:
                log(f"Odbudowa {split} po błędzie odczytu cache ({error})")
            else:
                log(f">> {split.upper()} z cache, {n} próbek")
                prepared[split] = values
                continue
        log(f"PRZYGOTOWANIE PRÓBEK {split.upper()}...")
        values = BlunderPredictorInput.from_samples(
            cfg, load_samples(data_dir, split=split), split.upper(), board_cache=boards
        )
        get_shared_engine().save_cache()
        payload = {field: getattr(values, field) for field in _ROW_FIELDS}
        payload.update(tokens=values.stored_tokens, history=values.history,
                       include_time_info=values.include_time_info, token_times=values.token_times)
        with NamedTemporaryFile(dir=splits_dir, suffix=".part", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            torch.save(payload, tmp_path)
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)
        prepared[split] = values
    return prepared


_ROW_FIELDS = ("player_elos", "opponent_elos", "player_ids", "plys", "time_controls",
               "clock_seconds", "labels")


def format_dict(dct: dict) -> str:
    for key in dct:
        if(dct[key] is list):
            return

def train_custom_predictor(
    predictor: CustomBlunderPredictor,
    data_dir: str | Path,
    result_dir: str | Path,
    epochs: int = 100,
    prepared_inputs: dict[str, BlunderPredictorInput] | None = None,
    patience: int = 8,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    batch_size: int = 1024,
    weight_decay: float = 1e-3,
    thresholds: tuple[float, ...] | None = None,
    cache_dir: str | Path | None = None,
    feature_batch_size: int = 256,
    cache_features: bool = True,
    parallel_features: bool = False,
) -> dict:
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = result_dir / "probe.pt"
    multi_gpu = (cache_features and parallel_features and torch.device(device) == torch.device("cuda")
                 and torch.cuda.device_count() > 1)
    print(f"multi_gpu = {multi_gpu}")
    primary, budget = training_device(device, parallel_features=multi_gpu)
    model = predictor.to(primary)
    if prepared_inputs is None:
        prepared_inputs = prepare_splits(data_dir, model.backbone.maia.cfg, cache_dir)
    if cache_features and isinstance(model.backbone, MaiaFeatureExtractor):
        prepared_inputs = prepare_features(
            model.backbone, prepared_inputs, cache_directory(data_dir, cache_dir),
            primary, budget, multi_gpu=multi_gpu, batch_size=feature_batch_size, log=log,
        )
        if primary.type == "cuda":
            torch.cuda.empty_cache()  # Release secondary replicas before training the head.
    if isinstance(model, CustomBlunderPredictorWithEmbeddings):
        prepared_inputs = {
            split: values.with_player_indices(model.player_to_idx)
            for split, values in prepared_inputs.items()
        }
    device = primary
    batch_size = fit_training_batch(model, prepared_inputs["train"], device, batch_size)
    limit = f", limit karty {budget / 1e9:g} GB" if budget else ""
    log(f">> Trening głowicy na {device}, batch_size={batch_size}{limit}")
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=predictor.learning_rate, weight_decay=weight_decay
    )
    best_loss, best_epoch, best_validation = float("inf"), 0, None
    stale_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        train = model.train_one_epoch(
            optimizer, prepared_inputs["train"], epoch=epoch,
            batch_size=batch_size, device=device,
        )
        validation = model.evaluate_predictor(
            prepared_inputs["validation"], batch_size=batch_size, device=device
        )
        history.append({"epoch": epoch, "train": train, "validation": validation})
        log(f"WALIDACJA {epoch}: {validation}")
        if validation["loss"] < best_loss - 1e-4:
            best_loss, best_epoch, best_validation = validation["loss"], epoch, validation
            stale_epochs = 0
            save_checkpoint(checkpoint_path, model)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint)
    if thresholds is not None:
        validation_by_threshold = model.evaluate_predictor_thresholds(
            prepared_inputs["validation"], thresholds, batch_size=batch_size, device=device
        )
        chosen_threshold = max(
            thresholds, key=lambda threshold: validation_by_threshold[threshold]["f1"]
        )
        model.threshold = chosen_threshold
        best_validation = validation_by_threshold[chosen_threshold]
        log(f"WYBRANY PRÓG {chosen_threshold}: F1 walidacji {best_validation['f1']:.4f}")
    test = model.evaluate_predictor(
        prepared_inputs["test"], batch_size=batch_size, device=device
    )
    predictor_type = (
        "personalized" if isinstance(model, PersonalizedBlunderPredictor)
        else "with_embeddings" if isinstance(model, CustomBlunderPredictorWithEmbeddings)
        else "simple"
    )
    result = {
        "predictor": predictor_type,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "batch_size": batch_size,
        "threshold": model.threshold,
        "validation": best_validation,
        "test": test,
        "history": history,
    }
    if thresholds is not None:
        result["validation_by_threshold"] = {
            str(threshold): validation_by_threshold[threshold] for threshold in thresholds
        }
    if isinstance(model, CustomBlunderPredictorWithEmbeddings):
        result["player_to_idx"] = model.player_to_idx
        result["embedding_dim"] = model.embedding_dim
        result["num_embeddings"] = model.num_embeddings
        result["total_embedding_dim"] = model.total_embedding_dim
    if isinstance(model, PersonalizedBlunderPredictor):
        result["variant"] = model.variant
        result["requested_embedding_dim"] = model.requested_embedding_dim
    write_json(result_dir / "metrics.json", result)
    return result


def train_custom_predictor(
    predictor: CustomBlunderPredictor,
    data_dir: str | Path,
    result_dir: str | Path,
    epochs: int = 100,
    prepared_inputs: dict[str, BlunderPredictorInput] | None = None,
    patience: int = 5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    batch_size: int = 1024,
    weight_decay: float = 1e-3,
    thresholds: tuple[float, ...] | None = None,
) -> dict:
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = result_dir / "probe.pt"
    model = predictor.to(device)
    if prepared_inputs is None:
        prepared_inputs = prepare_splits(data_dir, model.backbone.maia.cfg)
    if isinstance(model, CustomBlunderPredictorWithEmbeddings):
        prepared_inputs = {
            split: values.with_player_indices(model.player_to_idx)
            for split, values in prepared_inputs.items()
        }
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=predictor.learning_rate, weight_decay=weight_decay
    )
    best_loss, best_epoch, best_validation = float("inf"), 0, None
    stale_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        train = model.train_one_epoch(
            optimizer, prepared_inputs["train"], epoch=epoch,
            batch_size=batch_size, device=device,
        )
        validation = model.evaluate_predictor(
            prepared_inputs["validation"], batch_size=batch_size, device=device
        )
        history.append({"epoch": epoch, "train": train, "validation": validation})
        log(f"WALIDACJA {epoch}: {validation}")
        if validation["loss"] < best_loss - 1e-4:
            best_loss, best_epoch, best_validation = validation["loss"], epoch, validation
            stale_epochs = 0
            save_checkpoint(checkpoint_path, model)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint)
    if thresholds is not None:
        validation_by_threshold = model.evaluate_predictor_thresholds(
            prepared_inputs["validation"], thresholds, batch_size=batch_size, device=device
        )
        chosen_threshold = max(
            thresholds, key=lambda threshold: validation_by_threshold[threshold]["f1"]
        )
        model.threshold = chosen_threshold
        best_validation = validation_by_threshold[chosen_threshold]
        log(f"WYBRANY PRÓG {chosen_threshold}: F1 walidacji {best_validation['f1']:.4f}")
    test = model.evaluate_predictor(
        prepared_inputs["test"], batch_size=batch_size, device=device
    )
    predictor_type = (
        "rokach_deepfm" if isinstance(model, RokachBlunderPredictor)
        else "personalized" if isinstance(model, PersonalizedBlunderPredictor)
        else "with_embeddings" if isinstance(model, CustomBlunderPredictorWithEmbeddings)
        else "simple"
    )
    result = {
        "predictor": predictor_type,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "threshold": model.threshold,
        "validation": best_validation,
        "test": test,
        "history": history,
    }
    if thresholds is not None:
        result["validation_by_threshold"] = {
            str(threshold): validation_by_threshold[threshold] for threshold in thresholds
        }
    if isinstance(model, CustomBlunderPredictorWithEmbeddings):
        result["player_to_idx"] = model.player_to_idx
        result["embedding_dim"] = model.player_embedding.embedding_dim
    if isinstance(model, PersonalizedBlunderPredictor):
        result["variant"] = model.variant
        result["requested_embedding_dim"] = model.requested_embedding_dim
    if isinstance(model, RokachBlunderPredictor):
        result["architecture"] = model.architecture_config
    write_json(result_dir / "metrics.json", result)
    return result


from maia3.uci import load_model, parse_args
from maia3.model_registry import resolve_checkpoint_path

from itertools import product
import os 

def get_model(model_name: str, device: str):
    """Load the frozen MAIA3 backbone."""
    cfg = parse_args(["--model", model_name, "--device", device])
    cfg.checkpoint_path = resolve_checkpoint_path(cfg.model_spec)
    return load_model(cfg).eval()


def main_10112026() -> None:
    configure_logger("10112026")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maia = get_model("maia3-23m", device)
    log("WCZYTANO MODEL MAIA3")

    base_dir = Path(__file__).resolve().parent
    samples_path = base_dir / "position_samples" / "868064a9-7926-452a-b6d5-beaff1ff0088"
    if not samples_path.exists():
        raise ValueError(f"Brak katalogu próbek: {samples_path}")

    inputs = prepare_splits(samples_path, maia.cfg)
    players = read_manifest(samples_path)["players"]
    
    predictors = (
        ("simple", CustomBlunderPredictor(maia)),
        ("embedding1", CustomBlunderPredictorWithEmbeddings(maia, players, 1)),
        ("embedding32", CustomBlunderPredictorWithEmbeddings(maia, players, 32)),
        ("embedding64", CustomBlunderPredictorWithEmbeddings(maia, players, 64)),
        ("embedding1024", CustomBlunderPredictorWithEmbeddings(maia, players, 1024)),
    )
    
    for name, predictor in predictors:
        log(f"TRENING {name.upper()}")
        result = train_custom_predictor(
            predictor,
            samples_path,
            base_dir / f"dt-14112026-{name}_predictor_results",
            prepared_inputs=inputs, epochs=100,
        )
        log(f"WYNIKI NA TEST {name.upper()}: {result['test']}")


import time

def main_14112026() -> None:
    configure_logger("14112026")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maia = get_model("maia3-23m", device)
    log("WCZYTANO MODEL MAIA3")

    base_dir = Path(__file__).resolve().parent
    samples_path = base_dir / "position_samples" / "enriched-10112026"
    if not samples_path.exists():
        raise ValueError(f"Brak katalogu próbek: {samples_path}")

    inputs = prepare_splits(samples_path, maia.cfg)
    players = read_manifest(samples_path)["players"]
    
    thresholds = (
        0.10,
        0.25,
        0.5,
        0.70
    )
    pos_weights = (
        torch.tensor([0.85 / 0.15], device=device),
        torch.tensor([1], device=device),
        torch.tensor([2], device=device),
    )
    
    linear_hidden_dims = (
        256,
        128,
    )
    
    learning_rates = (
        1e-3,
        1e-4,
        1e-2,
        3e-4
    )
    
    weight_decays = (
        1e-4,
        1e-3,
        1e-2
    )
    dropouts = (
        None,
        0.2,
        0.4,
        0.5
    )
    
    cross = product(pos_weights, linear_hidden_dims, learning_rates, weight_decays, dropouts)
    for pos_weight, linear_hidden_dim, learning_rate, weight_decay, dropout in cross:
        
        d = f"{dropout}" if dropout is not None else "None"
        experiment_id = f"pw-{pos_weight.item():.4g}_lhd-{linear_hidden_dim}_lr-{learning_rate}_wd-{weight_decay}_dropout-{d}".upper()
        
        predictors = (
                ("simple", CustomBlunderPredictor(maia,pos_weight=pos_weight,linear_hidden_dim=linear_hidden_dim,learning_rate=learning_rate, dropout=dropout)),
                ("embedding512", CustomBlunderPredictorWithEmbeddings(maia, players, 512,pos_weight=pos_weight,linear_hidden_dim=linear_hidden_dim,learning_rate=learning_rate,dropout=dropout)),
                ("embedding1024", CustomBlunderPredictorWithEmbeddings(maia, players, 1024,pos_weight=pos_weight,linear_hidden_dim=linear_hidden_dim,learning_rate=learning_rate,dropout=dropout)),
                ("embedding64", CustomBlunderPredictorWithEmbeddings(maia, players, 64,pos_weight=pos_weight,linear_hidden_dim=linear_hidden_dim,learning_rate=learning_rate,dropout=dropout)),
                ("embedding256", CustomBlunderPredictorWithEmbeddings(maia, players, 256,pos_weight=pos_weight,linear_hidden_dim=linear_hidden_dim,learning_rate=learning_rate,dropout=dropout)),
            )
        
        
        
        for name, predictor in predictors:
            try:
                predictor_experiment = f"{name.upper()}_{experiment_id}"
                results_path = Path(base_dir / f"dt-14112026_{predictor_experiment}_predictor_results")
                if(os.path.exists(results_path)):
                    print("SKIP")
                    continue
                    
                log(f"TRENING {predictor_experiment}")

                result = train_custom_predictor(
                            predictor,
                            samples_path,
                            base_dir / f"dt-14112026_{predictor_experiment}_predictor_results",
                            weight_decay=weight_decay,
                            prepared_inputs=inputs, epochs=100, thresholds=thresholds,
                        )
                log(f"WYNIKI NA TEST {name.upper()}: {result['test']}")
                results_probe = results_path / "probe.pt"
                os.remove(results_probe)
            except Exception:
                continue
    

def main_15112026() -> None:
    configure_logger("15112026")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maia = get_model("maia3-23m", device)
    log("WCZYTANO MODEL MAIA3")

    base_dir = Path(__file__).resolve().parent
    samples_path = base_dir / "position_samples" / "enriched-10112026"
    if not samples_path.exists():
        raise ValueError(f"Brak katalogu próbek: {samples_path}")

    inputs = prepare_splits(samples_path, maia.cfg)
    players = read_manifest(samples_path)["players"]
    
    thresholds = (
        0.10,
        0.25,
        0.30,
        0.40,
        0.5,
    )
    pos_weights = [
        torch.tensor([0.85 / 0.15], device=device),
    ]
    
    linear_hidden_dims = (
        256,
        128,
    )
    
    learning_rates = (
        1e-3,
        # 1e-4,
        1e-2,
        # 3e-4
    )
    
    weight_decays = (
        1e-4,
        1e-3,
        # 1e-2
    )
    dropouts = (
        None,
        # 0.2,
        0.4
        # 0.5
    )
    
    pooling_methods = (
        "attention",
        "meanmax"
    )
    
    cross = product(pos_weights, linear_hidden_dims, learning_rates, weight_decays, dropouts,pooling_methods)
    for pos_weight, linear_hidden_dim, learning_rate, weight_decay, dropout,pooling_method in cross:
        
        d = f"{dropout}" if dropout is not None else "None"
        experiment_id = f"pw-{pos_weight.item():.4g}_lhd-{linear_hidden_dim}_lr-{learning_rate}_wd-{weight_decay}_dropout-{d}_pm-{pooling_method}".upper()
        
        predictor_kwargs = dict(
            pos_weight=pos_weight,
            linear_hidden_dim=linear_hidden_dim,
            learning_rate=learning_rate,
            dropout=dropout,
            pooling_method=pooling_method,
        )
        predictors = [
            ("simple", CustomBlunderPredictor(maia, **predictor_kwargs)),
            ("embedding32", CustomBlunderPredictorWithEmbeddings(maia, players, 32, **predictor_kwargs)),
            ("embedding64", CustomBlunderPredictorWithEmbeddings(maia, players, 64, **predictor_kwargs)),
        ]
        predictors.extend(
            (
                f"personalized_{variant}{embedding_dim}",
                PersonalizedBlunderPredictor(
                    maia, players, variant=variant, embedding_dim=embedding_dim,
                    **predictor_kwargs,
                ),
            )
            for variant, embedding_dim in product(
                ("bias", "interaction", "both"), (8, 32, 64)
            )
        )
        
        
        
        for name, predictor in predictors:
            predictor_experiment = f"{name.upper()}_{experiment_id}"
            results_path = base_dir / f"dt-15112026_{predictor_experiment}_predictor_results"
            if (results_path / "metrics.json").exists():
                log(f"SKIP {predictor_experiment}: wyniki już istnieją")
                continue
            log(f"TRENING {predictor_experiment}")
            result = train_custom_predictor(
                predictor,
                samples_path,
                results_path,
                weight_decay=weight_decay,
                prepared_inputs=inputs, epochs=100, thresholds=thresholds,
            )
            log(f"WYNIKI NA TEST {name.upper()}: {result['test']}")
            (results_path / "probe.pt").unlink(missing_ok=True)
    


def main_09112026() -> None:
    main_10112026()

def test():
    configure_logger("test")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maia = get_model("maia3-79m", device)
    log("WCZYTANO MODEL MAIA3")

    base_dir = Path(__file__).resolve().parent
    samples_path = base_dir / "position_samples" / "enriched-10112026"
    if not samples_path.exists():
        raise ValueError(f"Brak katalogu próbek: {samples_path}")

    inputs = prepare_splits(samples_path, maia.cfg)
    players = read_manifest(samples_path)["players"]
    
    thresholds = (
        0.10,
        0.25,
        0.30,
        0.40,
        0.5,
    )
    
    pos_weight = torch.tensor([0.85 / 0.15], device=device) 
    linear_hidden_dim = 256
    
    learning_rate = 1e-3
    
    weight_decay =  1e-4

    dropout = None
    
    pooling_method = "attention"
    
        
    d = f"{dropout}" if dropout is not None else "None"
    experiment_id = f"pw-{pos_weight.item():.4g}_lhd-{linear_hidden_dim}_lr-{learning_rate}_wd-{weight_decay}_dropout-{d}_pm-{pooling_method}".upper()
        
    predictor_kwargs = dict(
            pos_weight=pos_weight,
            linear_hidden_dim=linear_hidden_dim,
            learning_rate=learning_rate,
            dropout=dropout,
            pooling_method=pooling_method,
        )
    predictor = PersonalizedBlunderPredictor(maia,players, variant="both",  embedding_dim=64, **predictor_kwargs)
        
    predictor_experiment = f"maia3-79M_PERSONALIZED_BOTH64_{experiment_id}"
    results_path = base_dir / f"dt-15112026_{predictor_experiment}_predictor_results"
    log(f"TRENING {predictor_experiment}")
    result = train_custom_predictor(
                    predictor,
                    samples_path,
                    results_path,
                    weight_decay=weight_decay,
                    prepared_inputs=inputs, epochs=100, thresholds=thresholds,
                )
    log(f"WYNIKI NA TEST: {result['test']}")
    (results_path / "probe.pt").unlink(missing_ok=True)
    



def main06122026() -> None:
    """Small matched grid: simple vs concatenation vs Rokach-style DeepFM.

    Use the original split and loss for comparison. Rank configurations on
    validation F1; test metrics are descriptive and must not drive tuning.
    Retain checkpoints for subsequent XAI.
    """
    configure_logger("06122026")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = 313151
    torch.manual_seed(seed)
    maia = get_model("maia3-23m", device)
    base_dir = Path(__file__).resolve().parent
    samples_path = base_dir / "position_samples" / "advanced-rapid-2024-01_2024-07"
    if not samples_path.exists():
        raise ValueError(f"Brak katalogu próbek: {samples_path}")
    inputs = prepare_splits(samples_path, maia.cfg)
    # Construct the embedding vocabulary from actual training samples only.
    players = sorted(set(inputs["train"].player_ids))
    thresholds = tuple(i / 20 for i in range(1, 20))
    weight_decay = 1e-4
    linear_hidden_dim = 128
    pos_weight = torch.tensor([0.85 / 0.15], device=device)
    pooling_method = "meanmax"
    summary = []

    for learning_rate, dropout in product((1e-4, 1e-3), (None, 0.2)):
        kwargs = dict(
            pos_weight=pos_weight, linear_hidden_dim=linear_hidden_dim,
            learning_rate=learning_rate, dropout=dropout,
            pooling_method=pooling_method,
        )
        factories = (
            ("simple", lambda: CustomBlunderPredictor(maia, **kwargs)),
            ("embedding25", lambda: CustomBlunderPredictorWithEmbeddings(
                maia, players, embedding_dim=25, **kwargs)),
            ("rokach_deepfm25", lambda: RokachBlunderPredictor(
                maia, players, embedding_dim=25, deep_hidden_dim=32,
                deep_layers=1, head_layers=5, **kwargs)),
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
                torch.manual_seed(seed)
                predictor = factory()
                log(f"TRENING {experiment_id}")
                result = train_custom_predictor(
                    predictor, samples_path, result_dir,
                    prepared_inputs=inputs, epochs=50, patience=5,
                    weight_decay=weight_decay, thresholds=thresholds,
                    batch_size=1024, device=device,
                )
                del predictor
            summary.append({
                "experiment": experiment_id,
                "predictor": result["predictor"],
                "validation": result["validation"],
                "test": result["test"],
                "threshold": result["threshold"],
                "seed": seed,
                "checkpoint": str(result_dir / "probe.pt"),
            })
            log(f"WYNIKI {experiment_id}: VAL {result['validation']} | TEST {result['test']}")
    summary.sort(key=lambda row: row["validation"]["f1"], reverse=True)
    write_json(base_dir / "dt-06122026-summary.json", {
        "selection_metric": "validation.f1",
        "experiments": summary,
    })


# Alias consistent with the older date-based pipelines.
main_06122026 = main06122026


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=('06122026', 'test'), default='test')
    args = parser.parse_args()
    if args.experiment == '06122026':
        main06122026()
    else:
        test()


if __name__ == "__main__":
    main()
