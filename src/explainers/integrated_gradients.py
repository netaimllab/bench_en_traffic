from __future__ import annotations

from typing import Any

import numpy as np


def compute_integrated_gradients(
    model: Any,
    x: np.ndarray,
    *,
    background: np.ndarray | None = None,
    target_indices: np.ndarray | None = None,
    steps: int = 32,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute predicted-class Integrated Gradients for a fitted torch model."""
    import torch

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Integrated Gradients expects a 2D input, got {x.shape}")
    if steps < 2:
        raise ValueError("Integrated Gradients requires at least two integration steps")
    if background is None or len(background) == 0:
        baseline = np.zeros(x.shape[1], dtype=np.float32)
    else:
        baseline = np.asarray(background, dtype=np.float32).mean(axis=0)
    if target_indices is None:
        target_indices = np.asarray(model.predict_class_indices(x), dtype=np.int64)
    else:
        target_indices = np.asarray(target_indices, dtype=np.int64)
    if len(target_indices) != len(x):
        raise ValueError("target_indices length must match the number of input rows")

    device = model._resolve_device()
    attributions = np.empty_like(x, dtype=np.float32)
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    baseline_tensor = torch.as_tensor(baseline, dtype=torch.float32, device=device)

    for start in range(0, len(x), int(batch_size)):
        stop = min(start + int(batch_size), len(x))
        x_batch = torch.as_tensor(x[start:stop], dtype=torch.float32, device=device)
        targets = torch.as_tensor(
            target_indices[start:stop], dtype=torch.long, device=device
        )
        delta = x_batch - baseline_tensor
        gradient_sum = torch.zeros_like(x_batch)
        for alpha_index, alpha in enumerate(alphas):
            interpolated = (baseline_tensor + float(alpha) * delta).detach()
            interpolated.requires_grad_(True)
            logits = model.torch_logits(interpolated)
            selected = logits.gather(1, targets[:, None]).sum()
            gradient = torch.autograd.grad(selected, interpolated, retain_graph=False)[0]
            weight = 0.5 if alpha_index in {0, len(alphas) - 1} else 1.0
            gradient_sum += weight * gradient
        average_gradient = gradient_sum / float(steps)
        attributions[start:stop] = (delta * average_gradient).detach().cpu().numpy()
    return attributions


def integrated_gradients_completeness_error(
    model: Any,
    x: np.ndarray,
    attributions: np.ndarray,
    *,
    background: np.ndarray | None = None,
    target_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Return |sum(IG) - (target logit(x) - target logit(baseline))| per row."""
    import torch

    x = np.asarray(x, dtype=np.float32)
    attributions = np.asarray(attributions, dtype=np.float32)
    baseline = (
        np.zeros(x.shape[1], dtype=np.float32)
        if background is None or len(background) == 0
        else np.asarray(background, dtype=np.float32).mean(axis=0)
    )
    if target_indices is None:
        target_indices = np.asarray(model.predict_class_indices(x), dtype=np.int64)
    device = model._resolve_device()
    with torch.no_grad():
        x_tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        baseline_tensor = torch.as_tensor(
            np.repeat(baseline[None, :], len(x), axis=0),
            dtype=torch.float32,
            device=device,
        )
        targets = torch.as_tensor(target_indices, dtype=torch.long, device=device)
        x_logits = model.torch_logits(x_tensor).gather(1, targets[:, None]).squeeze(1)
        baseline_logits = (
            model.torch_logits(baseline_tensor).gather(1, targets[:, None]).squeeze(1)
        )
        difference = (x_logits - baseline_logits).cpu().numpy()
    return np.abs(attributions.sum(axis=1) - difference)
