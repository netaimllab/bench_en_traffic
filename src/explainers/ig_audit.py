"""Numerical diagnostics bound to each saved Integrated Gradients role."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from src.explainers.integrated_gradients import (
    compute_integrated_gradients,
    integrated_gradients_completeness_error,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def diagnose_role(
    model: Any, x: np.ndarray, local: np.ndarray, *, background: np.ndarray,
    target_indices: np.ndarray, steps: int, batch_size: int, n_repeat: int,
) -> dict[str, Any]:
    """Check saved attributions, not a replacement full-sample computation."""
    if x.ndim != 2 or x.shape != local.shape or not len(x):
        raise ValueError("IG input/attribution shapes must agree and be nonempty")
    if not np.isfinite(x).all() or not np.isfinite(local).all():
        raise ValueError("IG inputs and attributions must be finite")
    if background is None or not len(background) or not np.isfinite(background).all():
        raise ValueError("A finite, nonempty training background is required")
    if n_repeat < 1 or n_repeat > len(x):
        raise ValueError("Insufficient samples for the required repeatability check")
    errors = integrated_gradients_completeness_error(
        model, x, local, background=background, target_indices=target_indices,
    )
    repeated = compute_integrated_gradients(
        model, x[:n_repeat], background=background,
        target_indices=target_indices[:n_repeat], steps=steps, batch_size=batch_size,
    )
    return {
        "n_sampled": len(x), "n_features": x.shape[1], "steps": steps,
        "mean_completeness_error": float(np.mean(errors)),
        "max_completeness_error": float(np.max(errors)),
        "repeatability_n_samples": n_repeat,
        "repeatability_max_abs_difference": float(np.max(np.abs(repeated - local[:n_repeat]))),
        "repeatability_selection": "first_n_saved_rows",
    }


def bind_role(record: dict[str, Any], directory: Path, role: str) -> dict[str, Any]:
    suffix = "_train" if role == "train" else ""
    return {
        **record,
        "local_sha256": sha256(directory / f"local_ig{suffix}.npy"),
        "meta_sha256": sha256(directory / f"local_ig_meta{suffix}.csv"),
    }


def validate_roles(
    report: dict[str, Any], *, run_id: str, protocol: str,
    directory: Path, gates: dict[str, Any], steps: int,
) -> list[str]:
    """List missing roles, mismatched diagnostics and violations of numerical tolerances."""
    issues: list[str] = []
    expected = {"test", "train"} if protocol == "S2_forward_time" else {"test"}
    roles = report.get("roles", {})
    if report.get("schema_version") != 1 or report.get("run_id") != run_id:
        issues.append(f"IG role diagnostic identity/schema mismatch: {run_id}")
    if not isinstance(roles, dict) or set(roles) != expected:
        return issues + [f"IG numerical diagnostic roles must be {sorted(expected)}: {run_id}"]
    checks = {
        "mean_completeness_error": "max_mean_completeness_error",
        "max_completeness_error": "max_single_completeness_error",
        "repeatability_max_abs_difference": "max_repeatability_abs_difference",
    }
    for role, record in roles.items():
        prefix = f"{run_id}/{role}"
        try:
            for field, limit in checks.items():
                value = float(record[field])
                if not np.isfinite(value) or value < 0 or value > float(gates[limit]):
                    issues.append(f"IG {field} gate failed: {prefix}")
            n = int(record["repeatability_n_samples"])
            if (n < int(gates["min_repeatability_samples"])
                    or n > int(record["n_sampled"])):
                issues.append(f"IG repeatability sample-count gate failed: {prefix}")
            if int(record["steps"]) != steps:
                issues.append(f"IG step-count mismatch: {prefix}")
            if record.get("repeatability_selection") != "first_n_saved_rows":
                issues.append(f"IG repeatability selection is unspecified: {prefix}")
            bound = bind_role(record, directory, role)
            if any(record.get(key) != bound[key] for key in ("local_sha256", "meta_sha256")):
                issues.append(f"IG role diagnostics do not match saved artifacts: {prefix}")
            suffix = "_train" if role == "train" else ""
            local = np.load(directory / f"local_ig{suffix}.npy", mmap_mode="r")
            if local.shape != (int(record["n_sampled"]), int(record["n_features"])):
                issues.append(f"IG diagnostic shape mismatch: {prefix}")
            if not np.isfinite(local).all():
                issues.append(f"IG nonfinite saved attributions: {prefix}")
        except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
            issues.append(f"IG invalid or incomplete role diagnostics: {prefix}: {exc}")
    return issues
