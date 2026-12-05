"""GPU selection and memory limits for the frozen extractor and trained heads."""

import torch
from torch.nn import functional as F


def set_vram_budget(device, budget: int) -> bool:
    # mem_get_info includes CUDA contexts, libraries and other processes.
    with torch.cuda.device(device):
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved(device)
        non_allocator = total - free - reserved
        allowance = min(total, budget - non_allocator - 384 * 2**20)
        if allowance < max(reserved, 128 * 2**20):
            return False
        torch.cuda.set_per_process_memory_fraction(allowance / total, device)
    return True


def training_device(requested, *, parallel_features=False):
    target = torch.device(requested)
    if target.type != "cuda":
        return target, 0
    automatic = target.index is None and torch.cuda.device_count() > 1
    budget = (5 if automatic and parallel_features else 6) * 10**9
    candidates = range(torch.cuda.device_count()) if automatic else [
        torch.cuda.current_device() if target.index is None else target.index
    ]
    for index in candidates:
        device = torch.device("cuda", index)
        if set_vram_budget(device, budget):
            return device, budget
    raise RuntimeError(f"Brak miejsca na model w limicie {budget / 1e9:g} GB VRAM")


def fit_training_batch(model, samples, device, requested):
    size = min(requested, len(samples))
    if size < 1:
        raise ValueError("batch_size oraz liczba próbek muszą być dodatnie")
    if device.type != "cuda":
        return size

    def probe(n):
        # Include backward, Adam's two moments and the optimizer step. With zero
        # learning rate the probe does not train the head or change its weights.
        probe_optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=0.0)
        indices = torch.arange(n)
        logits = model._batch_logits(samples, indices, device)
        F.binary_cross_entropy_with_logits(
            logits, samples.labels[indices].to(device), pos_weight=model.pos_weight
        ).backward()
        probe_optimizer.step()

    mode = model.training
    model.train()
    try:
        with torch.random.fork_rng(devices=[device]):
            while True:
                try:
                    probe(size)
                    return size
                except torch.cuda.OutOfMemoryError:
                    if size == 1:
                        raise
                finally:
                    model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                size = max(1, size // 2)
    finally:
        model.train(mode)
