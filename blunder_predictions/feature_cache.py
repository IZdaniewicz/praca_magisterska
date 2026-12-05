"""Disk-backed, pre-pooling MAIA activations shared by splits, epochs and heads."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import closing
from copy import deepcopy
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sqlite3
from time import monotonic

import numpy as np
import torch

from .cuda_training import set_vram_budget


def _model_key(backbone, device):
    cfg = backbone.maia.cfg
    config = {k: getattr(cfg, k) for k in (
        "history", "include_time_info", "dim_vit", "num_heads", "use_gab",
        "use_relative_bias", "use_absolute_pe", "activation", "use_rms_norm",
    ) if hasattr(cfg, k)}
    digest = hashlib.sha256(json.dumps((
        "maia-square-features-v1", type(backbone).__qualname__, config, repr(backbone.maia), backbone.n_layers,
        backbone.mixed_precision, getattr(backbone, "fixed_elo", None), device.type, torch.__version__,
        torch.get_float32_matmul_precision(),
    ), sort_keys=True).encode())
    for name, value in backbone.state_dict().items():
        digest.update(f"{name}/{value.shape}/{value.dtype}".encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _input_keys(samples, cfg):
    columns = [samples.player_elos, samples.opponent_elos]
    if samples.history:
        if (samples.history, samples.include_time_info) != (cfg.history, cfg.include_time_info):
            raise ValueError("Niezgodna konfiguracja tokenów wejściowych MAIA")
        boards = samples.stored_tokens.numpy()
        if cfg.include_time_info:
            columns.extend(samples.token_times.unbind(1))
        tag = b"P"
    else:
        width = 12 * cfg.history + 3 * cfg.include_time_info
        boards = samples.stored_tokens[:, :, :width].numpy()
        tag = b"D" + boards.dtype.str.encode()
    metadata = np.column_stack([c.numpy() for c in columns]).astype("<f4")
    return [hashlib.blake2b(tag + board.tobytes() + meta.tobytes(), digest_size=24).digest()
            for board, meta in zip(boards, metadata)]


def _lookup(db, keys):
    found = {}
    for start in range(0, len(keys), 500):
        group = keys[start:start + 500]
        marks = ",".join("?" for _ in group)
        found.update(db.execute(f"SELECT key, id FROM features WHERE key IN ({marks})", group))
    return found


def _append(db, path, keys, vectors):
    # The SQL write lock also serializes appends to the mmap file. Flush the
    # data first; after an interruption the next writer reuses any orphan tail.
    with db:
        db.execute("BEGIN IMMEDIATE")
        found = _lookup(db, keys)
        missing = [i for i, key in enumerate(keys) if key not in found]
        if missing:
            first = db.execute("SELECT coalesce(max(id), -1) + 1 FROM features").fetchone()[0]
            values = vectors.numpy()
            with path.open("r+b") as buffer:
                offset = first * values[0].nbytes
                buffer.seek(offset)
                block = values if len(missing) == len(keys) else values[missing]
                block.tofile(buffer)
                buffer.truncate()
                buffer.flush()
                os.fsync(buffer.fileno())
            additions = [(keys[i], first + j) for j, i in enumerate(missing)]
            db.executemany("INSERT INTO features(key, id) VALUES (?, ?)", additions)
            found.update(additions)
        return found


class _Worker:
    def __init__(self, backbone, device, batch_size):
        self.backbone, self.device, self.batch_size = backbone, device, batch_size

    @torch.inference_mode()
    def extract(self, samples, indices):
        def run(batch):
            return self.backbone(
                samples.token_batch(batch, self.device),
                samples.player_elos[batch].to(self.device),
                samples.opponent_elos[batch].to(self.device),
            ).float().cpu().contiguous()

        outputs = []
        start = 0
        while start < len(indices):
            batch = indices[start:start + self.batch_size]
            try:
                outputs.append(run(batch))
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1 or self.device.type != "cuda":
                    raise
                self.batch_size = max(1, len(batch) // 2)
                continue
            start += len(batch)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def prepare_features(backbone, splits, root: Path, primary, budget, *, multi_gpu, batch_size=256, log=print):
    """Extract only missing positions, then expose the same read-only table to all heads."""
    if batch_size < 1:
        raise ValueError("Batch ekstrakcji musi być dodatni")
    cfg = backbone.maia.cfg
    directory = root / "features" / _model_key(backbone, primary)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "squares.f32"
    with path.open("ab"):
        pass
    width = 64 * cfg.dim_vit
    # Bound each CPU result and disk transaction to 64 MiB, even when a caller
    # requests a very large inference batch. OOM retries stay within this chunk.
    batch_size = min(batch_size, max(1, 64 * 2**20 // (width * 4)))
    workers = [_Worker(backbone, primary, batch_size)]
    row_ids = {}
    with closing(sqlite3.connect(directory / "index.sqlite", timeout=120)) as db, ThreadPoolExecutor(
        max_workers=torch.cuda.device_count() if multi_gpu else 1
    ) as pool:
        db.execute("CREATE TABLE IF NOT EXISTS features (id INTEGER PRIMARY KEY, key BLOB NOT NULL UNIQUE)")
        with db:
            db.execute("BEGIN IMMEDIATE")
            # Recover an interrupted or externally truncated data file.
            db.execute("DELETE FROM features WHERE id >= ?", (path.stat().st_size // (width * 4),))
        for split, samples in splits.items():
            keys = _input_keys(samples, cfg)
            unique = {key: i for i, key in enumerate(keys)}
            found = _lookup(db, list(unique))
            missing = [key for key in unique if key not in found]
            if multi_gpu and len(workers) == 1 and len(missing) >= 2 * batch_size:
                for i in range(torch.cuda.device_count()):
                    device = torch.device("cuda", i)
                    if device != primary and set_vram_budget(device, budget):
                        try:
                            replica = deepcopy(backbone).to(device).eval()
                        except torch.cuda.OutOfMemoryError:
                            continue
                        workers.append(_Worker(replica, device, batch_size))
            log(f">> MAIA {split}: {len(keys)} próbek, {len(missing)} nowych wejść do backbone'u, "
                f"urządzenia {', '.join(str(w.device) for w in workers)}, batch <= {batch_size}")
            pending = deque()
            remaining = iter(missing)
            started = last_log = monotonic()
            completed = 0

            def submit(worker):
                group = list(islice(remaining, worker.batch_size))
                if group:
                    indices = torch.tensor([unique[key] for key in group])
                    pending.append((worker, group, pool.submit(worker.extract, samples, indices)))

            for worker in workers:
                submit(worker)
            while pending:
                worker, group, task = pending.popleft()
                while True:
                    try:
                        vectors = task.result(timeout=10)
                        break
                    except TimeoutError:
                        if task.done():
                            raise
                        log(f">> MAIA {split}: {completed}/{len(missing)} zapisanych, "
                            f"obliczanie {len(group)} wejść na {worker.device}")
                        last_log = monotonic()
                if vectors.shape != (len(group), 64, cfg.dim_vit):
                    raise ValueError(f"Niezgodny kształt aktywacji MAIA: {vectors.shape}")
                submit(worker)  # Overlap the next forward with writing this batch.
                found.update(_append(db, path, group, vectors))
                completed += len(group)
                now = monotonic()
                if now - last_log >= 5 or completed == len(missing):
                    elapsed = now - started
                    rate = completed / max(elapsed, 1e-6)
                    eta = (len(missing) - completed) / rate
                    log(f">> MAIA {split}: zapisano {completed}/{len(missing)}, "
                        f"{rate:.0f} pozycji/s, pozostało około {eta:.0f} s")
                    last_log = now
            row_ids[split] = torch.tensor([found[key] for key in keys], dtype=torch.long)
        count = db.execute("SELECT coalesce(max(id), -1) + 1 FROM features").fetchone()[0]
    log(">> MAIA batch ekstrakcji: " + ", ".join(f"{w.device}={w.batch_size}" for w in workers))
    table = torch.from_file(str(path), size=count * width, dtype=torch.float32).view(count, 64, cfg.dim_vit)
    return {split: samples.with_features(table, row_ids[split]) for split, samples in splits.items()}
