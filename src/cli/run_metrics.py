from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import ensure_dirs, read_yaml
from src.common.io import read_table, write_table
from src.metrics.stability import attribution_shift, compute_edi, rank_correlation, sign_stability, tko_at_k


@dataclass
class ShapArtifact:
    run_id: str
    dataset_id: str
    protocol_id: str
    config_id: str
    model_name: str
    method: str
    seed: int
    manifest_path: Path
    test_time: pd.Timestamp
    local_shap: np.ndarray
    meta: pd.DataFrame
    global_abs: pd.DataFrame
    global_signed: pd.DataFrame
    feature_names: list[str]
    correct_only: bool


@dataclass
class PermArtifact:
    run_id: str
    dataset_id: str
    protocol_id: str
    config_id: str
    model_name: str
    seed: int
    manifest_path: Path
    test_time: pd.Timestamp
    perm: pd.DataFrame


@dataclass
class ManifestMeta:
    dataset_id: str
    protocol_id: str
    config_id: str
    test_time: pd.Timestamp


def _resolve_path(base: Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    return (base / p).resolve()


def _safe_corr(values_t1: np.ndarray, values_t2: np.ndarray) -> tuple[float, float]:
    rho, tau = rank_correlation(values_t1, values_t2)
    if np.isnan(rho):
        rho = 0.0
    if np.isnan(tau):
        tau = 0.0
    return float(rho), float(tau)


def _pair_type(i: int, j: int) -> str:
    return "adjacent" if j == i + 1 else "non_adjacent"


def _seed_pair(seed_t1: int, seed_t2: int) -> str:
    """Return a stable label for same-seed and cross-seed comparisons."""
    if int(seed_t1) == int(seed_t2):
        return str(int(seed_t1))
    a, b = sorted((int(seed_t1), int(seed_t2)))
    return f"{a}--{b}"


def _classify_explainer_coverage(
    pair_counts: dict[str, int], matched_count: int
) -> tuple[str, bool]:
    """Describe whether SHAP and PI have exactly comparable run-pair support.

    This check compares core SHAP and PI run pairs. Integrated Gradients is
    evaluated separately in the neural-network study.
    """
    shap_count = int(pair_counts.get("shap", 0))
    permutation_count = int(pair_counts.get("permutation", 0))
    matched_count = int(matched_count)
    positive_methods = {method for method, count in pair_counts.items() if int(count) > 0}
    if positive_methods == {"integrated_gradients"}:
        return "integrated_gradients_only", False
    if positive_methods.difference({"shap", "permutation"}):
        return "methods_not_comparable", False
    if shap_count == 0 and permutation_count == 0:
        return "methods_not_comparable", False
    if shap_count > 0 and permutation_count == 0:
        return "shap_only", False
    if permutation_count > 0 and shap_count == 0:
        return "permutation_only", False
    exact = shap_count == permutation_count == matched_count
    return ("exact_match", True) if exact else ("partial_overlap", False)


def _normalize_w1_for_sensitivity(
    value: float,
    reference_values: np.ndarray,
    *,
    method: str,
    quantile: float = 0.95,
) -> tuple[float, float]:
    """Normalize W1 using calibration-only reference values.

    Returns the normalized value and the scale/cut point used. The ECDF
    method returns NaN as its scale because it uses the full reference sample.
    """
    reference = np.asarray(reference_values, dtype=float)
    reference = reference[np.isfinite(reference)]
    if reference.size == 0:
        raise ValueError("W1 normalization sensitivity requires reference values")
    value = float(value)
    method = str(method)
    if method == "quantile_clip":
        if not 0.0 < float(quantile) <= 1.0:
            raise ValueError("quantile_clip requires quantile in (0, 1]")
        scale = max(float(np.quantile(reference, float(quantile))), 1e-8)
        return float(np.clip(value / scale, 0.0, 1.0)), scale
    if method == "minmax_clip":
        low = float(np.min(reference))
        high = float(np.max(reference))
        if high <= low:
            return float(value > high), high
        return float(np.clip((value - low) / (high - low), 0.0, 1.0)), high - low
    if method == "reference_ecdf":
        sorted_reference = np.sort(reference)
        normalized = np.searchsorted(sorted_reference, value, side="right") / sorted_reference.size
        return float(np.clip(normalized, 0.0, 1.0)), float("nan")
    if method == "omit_w1":
        return 0.0, float("nan")
    raise ValueError(f"Unsupported W1 normalization sensitivity method: {method!r}")


def _edi_from_normalized_w1(
    *,
    tko: float,
    rho: float,
    sign_stab: float,
    w1_normalized: float,
    weights: tuple[float, float, float, float],
) -> float:
    rho_normalized = (float(rho) + 1.0) / 2.0
    return float(
        weights[0] * (1.0 - float(tko))
        + weights[1] * (1.0 - rho_normalized)
        + weights[2] * (1.0 - float(sign_stab))
        + weights[3] * float(w1_normalized)
    )


def _load_manifest_meta(manifest_path: Path) -> ManifestMeta:
    manifest = read_table(manifest_path)
    if manifest.empty:
        return ManifestMeta(
            dataset_id="unknown",
            protocol_id="unknown",
            config_id=manifest_path.stem,
            test_time=pd.Timestamp.min,
        )

    dataset_id = str(manifest["dataset_id"].iloc[0]) if "dataset_id" in manifest.columns else "unknown"
    protocol_id = str(manifest["protocol_id"].iloc[0]) if "protocol_id" in manifest.columns else "unknown"
    config_id = str(manifest["config_id"].iloc[0]) if "config_id" in manifest.columns else manifest_path.stem

    if "role" in manifest.columns:
        test = manifest[manifest["role"] == "test"]
    else:
        test = manifest
    if test.empty or "timestamp" not in test.columns:
        test_time = pd.Timestamp.min
    else:
        test_time = pd.to_datetime(test["timestamp"]).max()

    return ManifestMeta(
        dataset_id=dataset_id,
        protocol_id=protocol_id,
        config_id=config_id,
        test_time=test_time,
    )


def _load_permutation(path: Path) -> pd.DataFrame:
    df = read_table(path)
    required = {"feature", "importance"}
    if not required.issubset(df.columns):
        raise ValueError(f"Permutation file missing required columns at {path}")
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def _role_file(stem: str, role_suffix: str, ext: str) -> str:
    if role_suffix:
        return f"{stem}{role_suffix}.{ext}"
    return f"{stem}.{ext}"


def _load_shap_artifact(
    *,
    output_root: Path,
    run_id: str,
    model_name: str,
    seed: int,
    manifest_path: Path,
    manifest_meta: ManifestMeta,
    correct_only: bool,
    role_suffix: str = "",
    artifact_prefix: str = "shap",
    method: str = "shap",
) -> ShapArtifact | None:
    run_dir = output_root / "results" / "checkpoints" / "explanations" / run_id
    local_path = run_dir / _role_file(f"local_{artifact_prefix}", role_suffix, "npy")
    meta_path = run_dir / _role_file(f"local_{artifact_prefix}_meta", role_suffix, "csv")
    abs_path = run_dir / _role_file(f"global_{artifact_prefix}_abs", role_suffix, "csv")
    signed_path = run_dir / _role_file(f"global_{artifact_prefix}_signed", role_suffix, "csv")

    needed = [local_path, meta_path, abs_path, signed_path]
    if not all(p.exists() for p in needed):
        return None

    # Use mmap mode to avoid eagerly loading all SHAP matrices into RAM.
    local = np.load(local_path, mmap_mode="r")
    if local.ndim != 2:
        raise ValueError(f"Expected 2D local SHAP array at {local_path}, got shape {local.shape}")

    meta = read_table(meta_path)
    if "label" not in meta.columns or "y_pred" not in meta.columns:
        raise ValueError(f"Missing required columns in {meta_path}; expected label and y_pred")
    if len(meta) != local.shape[0]:
        raise ValueError(
            f"local_shap row count ({local.shape[0]}) does not match metadata rows ({len(meta)}) for {run_id}"
        )

    g_abs = read_table(abs_path)
    g_signed = read_table(signed_path)
    if g_abs.empty or g_signed.empty:
        return None

    for g in [g_abs, g_signed]:
        if "class_id" not in g.columns:
            raise ValueError(f"global SHAP table missing class_id column: {run_id}")

    feature_names = [c for c in g_abs.columns if c not in {"class_id", "n_samples"}]
    if not feature_names:
        raise ValueError(f"No feature columns found in global SHAP table for {run_id}")

    g_abs = g_abs.set_index("class_id", drop=False)
    g_signed = g_signed.set_index("class_id", drop=False)

    return ShapArtifact(
        run_id=run_id,
        dataset_id=manifest_meta.dataset_id,
        protocol_id=manifest_meta.protocol_id,
        config_id=manifest_meta.config_id,
        model_name=model_name,
        method=method,
        seed=seed,
        manifest_path=manifest_path,
        test_time=manifest_meta.test_time,
        local_shap=local,
        meta=meta,
        global_abs=g_abs,
        global_signed=g_signed,
        feature_names=feature_names,
        correct_only=correct_only,
    )


def _class_local_subset(
    local: np.ndarray,
    meta: pd.DataFrame,
    class_id: int,
    target_n: int,
    *,
    correct_only: bool,
) -> np.ndarray:
    mask = meta["label"].to_numpy(dtype=int) == int(class_id)
    if correct_only:
        mask &= meta["y_pred"].to_numpy(dtype=int) == meta["label"].to_numpy(dtype=int)
    selected_n = int(mask.sum())
    if selected_n != target_n:
        raise ValueError(
            f"Attribution support mismatch for class {class_id}: "
            f"correct_only={correct_only} selects {selected_n} samples, "
            f"but the global summary records {target_n}."
        )
    return local[mask]


def _load_metrics_cfg(exp_cfg: dict[str, Any], output_root: Path) -> dict[str, Any]:
    cfg_path = exp_cfg.get("metrics_config", "configs/metrics/stability_metrics.yaml")
    p = Path(cfg_path)
    if not p.is_absolute():
        # Configuration paths are repository-relative; output_root controls
        # generated artifacts only. Retain the old output-root fallback for
        # temporary/legacy experiment layouts.
        repository_relative = p.resolve()
        p = repository_relative if repository_relative.exists() else _resolve_path(output_root, cfg_path)
    if not p.exists():
        return {}
    return read_yaml(p)


def _weight_configs_default() -> dict[str, tuple[float, float, float, float]]:
    return {
        "W0": (0.25, 0.25, 0.25, 0.25),
        "W1": (0.40, 0.20, 0.20, 0.20),
        "W2": (0.20, 0.40, 0.20, 0.20),
        "W3": (0.20, 0.20, 0.40, 0.20),
        "W4": (0.20, 0.20, 0.20, 0.40),
    }


def _normalize_weights(values: Any) -> tuple[float, float, float, float]:
    weights = tuple(float(v) for v in values)
    if len(weights) != 4:
        raise ValueError(f"EDI weights must contain exactly 4 values, got {len(weights)}")
    if any(w < 0 for w in weights):
        raise ValueError("EDI weights must be non-negative")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("EDI weights must sum to a positive value")
    return tuple(w / total for w in weights)  # type: ignore[return-value]


def _compute_shap_pair_rows(
    *,
    a: ShapArtifact,
    b: ShapArtifact,
    dataset_id: str,
    protocol_id: str,
    model_name: str,
    seed_t1: int,
    seed_t2: int,
    pair_type: str,
    config_id_t1: str,
    config_id_t2: str,
    run_id_t1: str,
    run_id_t2: str,
    sign_eps: float,
) -> list[dict[str, Any]]:
    if a.method != b.method:
        raise ValueError(f"Cannot compare attribution methods {a.method!r} and {b.method!r}")
    if a.correct_only != b.correct_only:
        raise ValueError("Cannot compare attribution artifacts with different sample-selection policies")
    pair_rows: list[dict[str, Any]] = []
    common_classes = sorted(set(a.global_abs.index).intersection(set(b.global_abs.index)))
    for cls in common_classes:
        row_a_abs = a.global_abs.loc[cls]
        row_b_abs = b.global_abs.loc[cls]
        row_a_signed = a.global_signed.loc[cls]
        row_b_signed = b.global_signed.loc[cls]

        common_features = [f for f in a.feature_names if f in b.feature_names]
        if not common_features:
            continue

        feat_a_abs = row_a_abs[common_features].to_numpy(dtype=float)
        feat_b_abs = row_b_abs[common_features].to_numpy(dtype=float)
        feat_a_signed = row_a_signed[common_features].to_numpy(dtype=float)
        feat_b_signed = row_b_signed[common_features].to_numpy(dtype=float)

        rank_a = [common_features[idx] for idx in np.argsort(-np.abs(feat_a_abs))]
        rank_b = [common_features[idx] for idx in np.argsort(-np.abs(feat_b_abs))]

        tko5 = tko_at_k(rank_a, rank_b, k=5)
        tko10 = tko_at_k(rank_a, rank_b, k=10)
        tko20 = tko_at_k(rank_a, rank_b, k=20)
        tko30 = tko_at_k(rank_a, rank_b, k=30)
        rho, tau = _safe_corr(np.abs(feat_a_abs), np.abs(feat_b_abs))
        sstab = sign_stability(feat_a_signed, feat_b_signed, eps=sign_eps)

        local_subsets = []
        for art, abs_row, signed_row in ((a, row_a_abs, row_a_signed), (b, row_b_abs, row_b_signed)):
            if "n_samples" not in abs_row or "n_samples" not in signed_row:
                raise ValueError(f"Missing attribution sample count for {art.run_id}, class {cls}")
            count = float(abs_row["n_samples"])
            if not np.isfinite(count) or count < 0 or count != int(count) or count != signed_row["n_samples"]:
                raise ValueError(f"Invalid or inconsistent attribution sample counts for {art.run_id}, class {cls}")
            try:
                local_subsets.append(_class_local_subset(
                    art.local_shap, art.meta, int(cls), int(count), correct_only=art.correct_only
                ))
            except ValueError as error:
                raise ValueError(f"{art.run_id}: {error}") from error
        local_a_cls, local_b_cls = local_subsets
        if local_a_cls.size == 0 or local_b_cls.size == 0:
            continue

        w1 = attribution_shift(local_a_cls, local_b_cls)
        pair_rows.append(
            {
                "method": a.method,
                "dataset_id": dataset_id,
                "protocol_id": protocol_id,
                "pair_type": pair_type,
                "model_name": model_name,
                # The scalar seed identifies the first endpoint; seed_pair identifies both.
                "seed": int(seed_t1),
                "seed_t1": int(seed_t1),
                "seed_t2": int(seed_t2),
                "seed_pair": _seed_pair(seed_t1, seed_t2),
                "class_id": int(cls),
                "config_id_t1": config_id_t1,
                "config_id_t2": config_id_t2,
                "run_id_t1": run_id_t1,
                "run_id_t2": run_id_t2,
                "tko_at_5": float(tko5),
                "tko_at_10": float(tko10),
                "tko_at_20": float(tko20),
                "tko_at_30": float(tko30),
                "spearman_rho": float(rho),
                "kendall_tau": float(tau),
                "sign_stability": float(sstab),
                "w1_shift": float(w1),
                "n_class_t1": int(local_a_cls.shape[0]),
                "n_class_t2": int(local_b_cls.shape[0]),
            }
        )
    return pair_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute stability metrics from explanation artifacts")
    parser.add_argument("--config", required=True, help="Experiment YAML")
    args = parser.parse_args()

    exp_cfg = read_yaml(args.config)
    output_root = Path(exp_cfg.get("output_root", ".")).resolve()
    metrics_cfg = _load_metrics_cfg(exp_cfg, output_root)

    metrics_path = output_root / "results" / "tables" / "predictive_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("predictive_metrics.csv not found. Run training first.")

    runs_df = read_table(metrics_path)
    dataset_cfg = read_yaml(exp_cfg["dataset_config"]) if "dataset_config" in exp_cfg else {}
    dataset_id_filter = str(dataset_cfg.get("dataset_id", "")) if isinstance(dataset_cfg, dict) else ""
    if dataset_id_filter and "dataset_id" in runs_df.columns:
        runs_df = runs_df[runs_df["dataset_id"].astype(str) == dataset_id_filter].copy()
    allowed_protocols_raw = exp_cfg.get("protocol_ids")
    if allowed_protocols_raw and "protocol_id" in runs_df.columns:
        allowed_protocols = set(str(p) for p in allowed_protocols_raw)
        runs_df = runs_df[runs_df["protocol_id"].astype(str).isin(allowed_protocols)].copy()
    allowed_config_ids_raw = exp_cfg.get("allowed_config_ids")
    if allowed_config_ids_raw and "config_id" in runs_df.columns:
        allowed_config_ids = set(str(c) for c in allowed_config_ids_raw)
        runs_df = runs_df[runs_df["config_id"].astype(str).isin(allowed_config_ids)].copy()
    model_seed_list_raw = exp_cfg.get("model_seed_list")
    if model_seed_list_raw and "seed" in runs_df.columns:
        allowed_model_seeds = set(int(s) for s in model_seed_list_raw)
        runs_df = runs_df[runs_df["seed"].astype(int).isin(allowed_model_seeds)].copy()
    elif "seed" in runs_df.columns and exp_cfg.get("seed_list"):
        allowed_split_seeds = set(int(s) for s in exp_cfg.get("seed_list", []))
        runs_df = runs_df[runs_df["seed"].astype(int).isin(allowed_split_seeds)].copy()
    if runs_df.empty:
        raise RuntimeError("predictive_metrics.csv is empty; nothing to score.")

    shap_artifacts: list[ShapArtifact] = []
    shap_test_by_run: dict[str, ShapArtifact] = {}
    shap_train_by_run: dict[str, ShapArtifact] = {}
    perm_artifacts: list[PermArtifact] = []
    correct_only = bool(exp_cfg.get("explain", {}).get("correct_only_global", True))

    for _, row in runs_df.iterrows():
        run_id = str(row["run_id"])
        model_name = str(row["model_name"])
        model_family = str(row.get("model_family", model_name))
        artifact_prefix = "ig" if model_family == "mlp" else "shap"
        attribution_method = "integrated_gradients" if model_family == "mlp" else "shap"
        seed = int(row["seed"])
        manifest_path = _resolve_path(output_root, str(row["manifest"]))
        if not manifest_path.exists():
            continue
        manifest_meta = _load_manifest_meta(manifest_path)

        perm_path = output_root / "results" / "checkpoints" / "explanations" / run_id / "global_permutation.csv"
        if perm_path.exists():
            perm_artifacts.append(
                PermArtifact(
                    run_id=run_id,
                    dataset_id=manifest_meta.dataset_id,
                    protocol_id=manifest_meta.protocol_id,
                    config_id=manifest_meta.config_id,
                    model_name=model_name,
                    seed=seed,
                    manifest_path=manifest_path,
                    test_time=manifest_meta.test_time,
                    perm=_load_permutation(perm_path),
                )
            )

        shap_art = _load_shap_artifact(
            output_root=output_root,
            run_id=run_id,
            model_name=model_name,
            seed=seed,
            manifest_path=manifest_path,
            manifest_meta=manifest_meta,
            artifact_prefix=artifact_prefix,
            method=attribution_method,
            correct_only=correct_only,
        )
        if shap_art is not None:
            shap_artifacts.append(shap_art)
            shap_test_by_run[run_id] = shap_art

        shap_train = _load_shap_artifact(
            output_root=output_root,
            run_id=run_id,
            model_name=model_name,
            seed=seed,
            manifest_path=manifest_path,
            manifest_meta=manifest_meta,
            role_suffix="_train",
            artifact_prefix=artifact_prefix,
            method=attribution_method,
            correct_only=correct_only,
        )
        if shap_train is not None:
            shap_train_by_run[run_id] = shap_train

    rows: list[dict[str, Any]] = []
    normalization_sensitivity_rows: list[dict[str, Any]] = []

    # SHAP: full class-conditional metrics with EDI components.
    if shap_artifacts:
        edi_cfg = metrics_cfg.get("edi", {})
        edi_weights = _normalize_weights(edi_cfg.get("weights", [0.25, 0.25, 0.25, 0.25]))
        legacy_ref_tokens = [str(x) for x in edi_cfg.get("w1_reference_manifest_ids", [])]
        ref_by_dataset_raw = edi_cfg.get("w1_reference_config_ids_by_dataset", {}) or {}
        ref_by_dataset = {
            str(ds): [str(config_id) for config_id in config_ids]
            for ds, config_ids in ref_by_dataset_raw.items()
        }
        require_reference_match = bool(edi_cfg.get("require_reference_match", False))
        w1_reference_quantile = float(edi_cfg.get("w1_reference_quantile", 0.95))
        if not 0.0 < w1_reference_quantile <= 1.0:
            raise ValueError("edi.w1_reference_quantile must be in (0, 1]")
        sign_eps = float(edi_cfg.get("sign_eps", 1e-6))

        shap_pre_rows: list[dict[str, Any]] = []

        # S2 strict path: compare train-period vs test-period explanations within each run.
        for run_id, test_art in shap_test_by_run.items():
            if test_art.protocol_id != "S2_forward_time":
                continue
            train_art = shap_train_by_run.get(run_id)
            if train_art is None:
                continue
            shap_pre_rows.extend(
                _compute_shap_pair_rows(
                    a=train_art,
                    b=test_art,
                    dataset_id=test_art.dataset_id,
                    protocol_id=test_art.protocol_id,
                    model_name=test_art.model_name,
                    seed_t1=int(train_art.seed),
                    seed_t2=int(test_art.seed),
                    pair_type="train_vs_test",
                    config_id_t1=train_art.config_id,
                    config_id_t2=test_art.config_id,
                    run_id_t1=f"{run_id}::train",
                    run_id_t2=f"{run_id}::test",
                    sign_eps=sign_eps,
                )
            )

        # S1 compares fits from different seeds in the same period. Both the fitted
        # model and the sampled flows can vary, so this measures end-to-end repeatability.
        s1_groups: dict[tuple, list[ShapArtifact]] = defaultdict(list)
        for art in shap_artifacts:
            if art.protocol_id != "S1_in_time":
                continue
            key = (
                art.dataset_id,
                art.protocol_id,
                art.model_name,
                art.method,
                art.config_id,
            )
            s1_groups[key].append(art)

        for (
            dataset_id,
            protocol_id,
            model_name,
            _method,
            config_id,
        ), group_arts in s1_groups.items():
            group_arts.sort(key=lambda a: int(a.seed))
            for i in range(len(group_arts) - 1):
                for j in range(i + 1, len(group_arts)):
                    a = group_arts[i]
                    b = group_arts[j]
                    shap_pre_rows.extend(
                        _compute_shap_pair_rows(
                            a=a,
                            b=b,
                            dataset_id=str(dataset_id),
                            protocol_id=str(protocol_id),
                            model_name=str(model_name),
                            seed_t1=int(a.seed),
                            seed_t2=int(b.seed),
                            pair_type="within_period_cross_seed",
                            config_id_t1=str(config_id),
                            config_id_t2=str(config_id),
                            run_id_t1=a.run_id,
                            run_id_t2=b.run_id,
                            sign_eps=sign_eps,
                        )
                    )

        # Temporal comparisons across runs for S3 and other non-S1/S2 protocols.
        # Group artifacts directly (not via DataFrame) to preserve ShapArtifact objects.
        shap_groups: dict[tuple, list[ShapArtifact]] = defaultdict(list)
        for art in shap_artifacts:
            if art.protocol_id in {"S1_in_time", "S2_forward_time"}:
                continue
            key = (
                art.dataset_id,
                art.protocol_id,
                art.model_name,
                art.method,
                art.seed,
            )
            shap_groups[key].append(art)

        for (
            dataset_id,
            protocol_id,
            model_name,
            _method,
            seed,
        ), group_arts in shap_groups.items():
            group_arts.sort(key=lambda a: a.test_time)
            if len(group_arts) < 2:
                continue

            for i in range(len(group_arts) - 1):
                for j in range(i + 1, len(group_arts)):
                    a = group_arts[i]
                    b = group_arts[j]
                    shap_pre_rows.extend(
                        _compute_shap_pair_rows(
                            a=a,
                            b=b,
                            dataset_id=str(dataset_id),
                            protocol_id=str(protocol_id),
                            model_name=str(model_name),
                            seed_t1=int(seed),
                            seed_t2=int(seed),
                            pair_type=_pair_type(i, j),
                            config_id_t1=a.config_id,
                            config_id_t2=b.config_id,
                            run_id_t1=a.run_id,
                            run_id_t2=b.run_id,
                            sign_eps=sign_eps,
                        )
                    )

        # Use the dataset-specific scale first, then the global scale. If
        # neither is set, compute the quantile using the configured reference.
        w1_ref95_frozen = edi_cfg.get("w1_ref95_frozen")
        w1_ref95_frozen_by_dataset = edi_cfg.get("w1_ref95_frozen_by_dataset", {}) or {}
        w1_ref95_frozen_by_dataset = {str(k): float(v) for k, v in w1_ref95_frozen_by_dataset.items()}

        datasets_seen = sorted({str(r["dataset_id"]) for r in shap_pre_rows}) if shap_pre_rows else []
        w1_ref95_by_dataset: dict[str, float] = {}
        w1_ref95_source_by_dataset: dict[str, str] = {}
        w1_reference_values_by_dataset: dict[str, np.ndarray] = {}
        calibration_rows: list[dict[str, Any]] = []
        for ds in datasets_seen:
            ds_rows = [r for r in shap_pre_rows if str(r["dataset_id"]) == ds]
            ds_ref_tokens = ref_by_dataset.get(ds, legacy_ref_tokens)
            matched_reference_rows = [
                r
                for r in ds_rows
                if str(r.get("protocol_id")) == "S1_in_time"
                and str(r.get("pair_type")) == "within_period_cross_seed"
                and str(r.get("config_id_t1")) in ds_ref_tokens
                and str(r.get("config_id_t2")) in ds_ref_tokens
            ]
            w1_reference_values_by_dataset[ds] = np.asarray(
                [float(r["w1_shift"]) for r in matched_reference_rows],
                dtype=float,
            )
            if ds in w1_ref95_frozen_by_dataset:
                w1_ref95_by_dataset[ds] = float(w1_ref95_frozen_by_dataset[ds])
                w1_ref95_source_by_dataset[ds] = "frozen_per_dataset"
                print(f"Using frozen W1_ref95[{ds}] = {w1_ref95_by_dataset[ds]:.6f} from config")
            elif w1_ref95_frozen is not None:
                w1_ref95_by_dataset[ds] = float(w1_ref95_frozen)
                w1_ref95_source_by_dataset[ds] = "frozen_global"
                print(f"Using frozen W1_ref95 = {w1_ref95_by_dataset[ds]:.6f} (global, applied to {ds})")
            else:
                w1_all = [float(r["w1_shift"]) for r in ds_rows]
                if matched_reference_rows:
                    w1_ref = [float(r["w1_shift"]) for r in matched_reference_rows]
                    w1_ref95_by_dataset[ds] = float(
                        np.quantile(w1_ref, w1_reference_quantile)
                    )
                    w1_ref95_source_by_dataset[ds] = "s1_within_period_reference_computed"
                else:
                    if require_reference_match:
                        raise RuntimeError(
                            f"No S1 within-period W1 calibration rows matched dataset={ds!r} "
                            f"and configs={ds_ref_tokens!r}"
                        )
                    w1_ref95_by_dataset[ds] = (
                        float(np.quantile(w1_all, w1_reference_quantile)) if w1_all else 1.0
                    )
                    w1_ref95_source_by_dataset[ds] = "legacy_all_pairs"
                v = w1_ref95_by_dataset[ds]
                print(f"Computed W1_ref95[{ds}] = {v:.6f} (source: {w1_ref95_source_by_dataset[ds]})")


            calibration_rows.append(
                {
                    "dataset_id": ds,
                    "quantile": w1_reference_quantile,
                    "w1_ref95": float(w1_ref95_by_dataset[ds]),
                    "source": w1_ref95_source_by_dataset[ds],
                    "reference_config_ids": ";".join(ds_ref_tokens),
                    "reference_pair_type": "within_period_cross_seed",
                    "n_reference_rows": int(len(matched_reference_rows)),
                }
            )

        write_table(
            pd.DataFrame(calibration_rows),
            output_root / "results" / "tables" / "w1_calibration.csv",
        )

        # Backwards-compatible scalar: used by the ablation block below; we
        # keep it for downstream code that does not yet branch on dataset_id.
        w1_ref95 = next(iter(w1_ref95_by_dataset.values()), 1.0)
        w1_ref95_source = next(iter(w1_ref95_source_by_dataset.values()), "default")

        if shap_pre_rows:
            for ds in list(w1_ref95_by_dataset):
                w1_ref95_by_dataset[ds] = max(float(w1_ref95_by_dataset[ds]), 1e-8)

            for r in shap_pre_rows:
                ds = str(r["dataset_id"])
                w1_ref95_r = w1_ref95_by_dataset.get(ds, w1_ref95)
                w1_src_r = w1_ref95_source_by_dataset.get(ds, w1_ref95_source)
                edi = compute_edi(
                    tko=float(r["tko_at_10"]),
                    rho=float(r["spearman_rho"]),
                    sign_stab=float(r["sign_stability"]),
                    w1_shift=float(r["w1_shift"]),
                    w1_ref95=w1_ref95_r,
                    weights=edi_weights,
                )
                rho_norm = (float(r["spearman_rho"]) + 1.0) / 2.0
                edi_pi = 0.5 * (1.0 - float(r["tko_at_10"])) + 0.5 * (1.0 - rho_norm)

                r["edi"] = float(edi)
                r["edi_pi"] = float(edi_pi)
                r["w1_ref95"] = float(w1_ref95_r)
                r["w1_ref95_source"] = w1_src_r
                rows.append(r)

            # EDI weight-sensitivity ablation table.
            weight_cfgs_raw = metrics_cfg.get("edi_weight_configs", None)
            weight_cfgs = (
                _weight_configs_default()
                if weight_cfgs_raw is None
                else {str(k): _normalize_weights(v) for k, v in weight_cfgs_raw.items()}
            )
            ablation_rows: list[dict[str, Any]] = []
            for r in shap_pre_rows:
                ds_r = str(r["dataset_id"])
                w1_ref95_r = w1_ref95_by_dataset.get(ds_r, w1_ref95)
                for weight_id, w in weight_cfgs.items():
                    ab_edi = compute_edi(
                        tko=float(r["tko_at_10"]),
                        rho=float(r["spearman_rho"]),
                        sign_stab=float(r["sign_stability"]),
                        w1_shift=float(r["w1_shift"]),
                        w1_ref95=w1_ref95_r,
                        weights=w,
                    )
                    ablation_rows.append(
                        {
                            "weight_id": weight_id,
                            "weights": str(tuple(float(x) for x in w)),
                            "dataset_id": r["dataset_id"],
                            "protocol_id": r["protocol_id"],
                            "model_name": r["model_name"],
                            "seed": r["seed"],
                            "seed_t1": r["seed_t1"],
                            "seed_t2": r["seed_t2"],
                            "seed_pair": r["seed_pair"],
                            "class_id": r["class_id"],
                            "pair_type": r["pair_type"],
                            "config_id_t1": r["config_id_t1"],
                            "config_id_t2": r["config_id_t2"],
                            "run_id_t1": r["run_id_t1"],
                            "run_id_t2": r["run_id_t2"],
                            "edi": float(ab_edi),
                        }
                    )

            ablation_df = pd.DataFrame(ablation_rows)
            write_table(ablation_df, output_root / "results" / "tables" / "ablation_edi_weights.csv")

            # Inter-metric correlation table.
            shap_metrics_df = pd.DataFrame([r for r in rows if str(r.get("method")) == "shap"])
            metric_cols = ["tko_at_10", "spearman_rho", "kendall_tau", "sign_stability", "w1_shift", "edi"]
            if len(shap_metrics_df) >= 2:
                pear = shap_metrics_df[metric_cols].corr(method="pearson")
                spear = shap_metrics_df[metric_cols].corr(method="spearman")

                corr_rows = []
                for a_metric in metric_cols:
                    for b_metric in metric_cols:
                        corr_rows.append(
                            {
                                "metric_a": a_metric,
                                "metric_b": b_metric,
                                "pearson": float(pear.loc[a_metric, b_metric]),
                                "spearman": float(spear.loc[a_metric, b_metric]),
                            }
                        )
                corr_df = pd.DataFrame(corr_rows)
            else:
                corr_df = pd.DataFrame(columns=["metric_a", "metric_b", "pearson", "spearman"])
            write_table(corr_df, output_root / "results" / "tables" / "inter_metric_correlation.csv")

            # W1 normalization sensitivity. Every transform is
            # calibrated from the same declared S1 reference rows; no temporal
            # evaluation row contributes to its own normalization.
            normalization_cfgs = metrics_cfg.get("edi_normalization_configs", {}) or {}
            for r in shap_pre_rows:
                dataset_id = str(r["dataset_id"])
                reference_values = w1_reference_values_by_dataset.get(
                    dataset_id, np.asarray([], dtype=float)
                )
                if reference_values.size == 0:
                    continue
                for normalization_id, normalization_cfg in normalization_cfgs.items():
                    method = str(normalization_cfg["method"])
                    quantile = float(normalization_cfg.get("quantile", 0.95))
                    use_primary_reference = bool(
                        normalization_cfg.get("use_primary_reference", False)
                    )
                    if use_primary_reference:
                        if method != "quantile_clip":
                            raise ValueError(
                                "use_primary_reference is valid only for quantile_clip"
                            )
                        reference_scale = max(
                            float(w1_ref95_by_dataset[dataset_id]), 1e-8
                        )
                        w1_normalized = float(
                            np.clip(float(r["w1_shift"]) / reference_scale, 0.0, 1.0)
                        )
                    else:
                        w1_normalized, reference_scale = _normalize_w1_for_sensitivity(
                            float(r["w1_shift"]),
                            reference_values,
                            method=method,
                            quantile=quantile,
                        )
                    sensitivity_weights = edi_weights
                    if method == "omit_w1":
                        retained_total = float(sum(edi_weights[:3]))
                        if retained_total <= 0:
                            raise ValueError("Cannot omit W1 when all other EDI weights are zero")
                        sensitivity_weights = (
                            edi_weights[0] / retained_total,
                            edi_weights[1] / retained_total,
                            edi_weights[2] / retained_total,
                            0.0,
                        )
                    normalization_sensitivity_rows.append(
                        {
                            "normalization_id": str(normalization_id),
                            "normalization_method": method,
                            "normalization_quantile": quantile if method == "quantile_clip" else np.nan,
                            "method": r["method"],
                            "dataset_id": dataset_id,
                            "protocol_id": r["protocol_id"],
                            "model_name": r["model_name"],
                            "seed": r["seed"],
                            "seed_t1": r["seed_t1"],
                            "seed_t2": r["seed_t2"],
                            "seed_pair": r["seed_pair"],
                            "class_id": r["class_id"],
                            "pair_type": r["pair_type"],
                            "config_id_t1": r["config_id_t1"],
                            "config_id_t2": r["config_id_t2"],
                            "run_id_t1": r["run_id_t1"],
                            "run_id_t2": r["run_id_t2"],
                            "w1_shift": float(r["w1_shift"]),
                            "w1_normalized": w1_normalized,
                            "reference_scale": reference_scale,
                            "n_reference_rows": int(reference_values.size),
                            "effective_weights": str(tuple(float(v) for v in sensitivity_weights)),
                            "edi": _edi_from_normalized_w1(
                                tko=float(r["tko_at_10"]),
                                rho=float(r["spearman_rho"]),
                                sign_stab=float(r["sign_stability"]),
                                w1_normalized=w1_normalized,
                                weights=sensitivity_weights,
                            ),
                        }
                    )
        else:
            write_table(
                pd.DataFrame(
                    columns=[
                        "weight_id",
                        "weights",
                        "dataset_id",
                        "protocol_id",
                        "model_name",
                        "seed",
                        "seed_t1",
                        "seed_t2",
                        "seed_pair",
                        "class_id",
                        "pair_type",
                        "config_id_t1",
                        "config_id_t2",
                        "run_id_t1",
                        "run_id_t2",
                        "edi",
                    ]
                ),
                output_root / "results" / "tables" / "ablation_edi_weights.csv",
            )
            write_table(
                pd.DataFrame(columns=["metric_a", "metric_b", "pearson", "spearman"]),
                output_root / "results" / "tables" / "inter_metric_correlation.csv",
            )
    else:
        write_table(
            pd.DataFrame(
                columns=[
                    "weight_id",
                    "weights",
                    "dataset_id",
                    "protocol_id",
                    "model_name",
                    "seed",
                    "seed_t1",
                    "seed_t2",
                    "seed_pair",
                    "class_id",
                    "pair_type",
                    "config_id_t1",
                    "config_id_t2",
                    "run_id_t1",
                    "run_id_t2",
                    "edi",
                ]
            ),
            output_root / "results" / "tables" / "ablation_edi_weights.csv",
        )
        write_table(
            pd.DataFrame(columns=["metric_a", "metric_b", "pearson", "spearman"]),
            output_root / "results" / "tables" / "inter_metric_correlation.csv",
        )

    # Permutation-only fallback metrics.
    # Group artifacts directly to preserve PermArtifact objects.
    perm_s1_groups: dict[tuple, list[PermArtifact]] = defaultdict(list)
    for part in perm_artifacts:
        if part.protocol_id != "S1_in_time":
            continue
        key = (part.dataset_id, part.protocol_id, part.model_name, part.config_id)
        perm_s1_groups[key].append(part)

    perm_pairs: list[tuple[PermArtifact, PermArtifact, str]] = []
    for perm_group_arts in perm_s1_groups.values():
        perm_group_arts.sort(key=lambda p: int(p.seed))
        for i in range(len(perm_group_arts) - 1):
            for j in range(i + 1, len(perm_group_arts)):
                perm_pairs.append(
                    (perm_group_arts[i], perm_group_arts[j], "within_period_cross_seed")
                )

    perm_groups: dict[tuple, list[PermArtifact]] = defaultdict(list)
    for part in perm_artifacts:
        if part.protocol_id in {"S1_in_time", "S2_forward_time"}:
            continue
        key = (part.dataset_id, part.protocol_id, part.model_name, part.seed)
        perm_groups[key].append(part)

    for (dataset_id, protocol_id, model_name, seed), perm_group_arts in perm_groups.items():
        perm_group_arts.sort(key=lambda p: p.test_time)
        if len(perm_group_arts) < 2:
            continue

        for i in range(len(perm_group_arts) - 1):
            for j in range(i + 1, len(perm_group_arts)):
                a = perm_group_arts[i]
                b = perm_group_arts[j]
                perm_pairs.append((perm_group_arts[i], perm_group_arts[j], _pair_type(i, j)))

    for a, b, pair_type in perm_pairs:
        merged = a.perm.merge(b.perm, on="feature", suffixes=("_a", "_b"))
        if merged.empty:
            continue

        rank_a = merged.sort_values("importance_a", ascending=False)["feature"].tolist()
        rank_b = merged.sort_values("importance_b", ascending=False)["feature"].tolist()
        tko10 = tko_at_k(rank_a, rank_b, k=10)
        rho, tau = _safe_corr(
            merged["importance_a"].to_numpy(dtype=float),
            merged["importance_b"].to_numpy(dtype=float),
        )
        rho_norm = (rho + 1.0) / 2.0
        edi_pi = 0.5 * (1.0 - tko10) + 0.5 * (1.0 - rho_norm)

        rows.append(
            {
                "method": "permutation",
                "dataset_id": a.dataset_id,
                "protocol_id": a.protocol_id,
                "pair_type": pair_type,
                "model_name": a.model_name,
                "seed": int(a.seed),
                "seed_t1": int(a.seed),
                "seed_t2": int(b.seed),
                "seed_pair": _seed_pair(a.seed, b.seed),
                "class_id": -1,
                "config_id_t1": a.config_id,
                "config_id_t2": b.config_id,
                "run_id_t1": a.run_id,
                "run_id_t2": b.run_id,
                "tko_at_10": float(tko10),
                "spearman_rho": float(rho),
                "kendall_tau": float(tau),
                "sign_stability": float("nan"),
                "w1_shift": float("nan"),
                "edi": float("nan"),
                "edi_pi": float(edi_pi),
                "n_class_t1": int(a.perm.shape[0]),
                "n_class_t2": int(b.perm.shape[0]),
                "w1_ref95": float("nan"),
                "w1_ref95_source": "n/a",
            }
        )

    normalization_columns = [
        "normalization_id",
        "normalization_method",
        "normalization_quantile",
        "method",
        "dataset_id",
        "protocol_id",
        "model_name",
        "seed",
        "seed_t1",
        "seed_t2",
        "seed_pair",
        "class_id",
        "pair_type",
        "config_id_t1",
        "config_id_t2",
        "run_id_t1",
        "run_id_t2",
        "w1_shift",
        "w1_normalized",
        "reference_scale",
        "n_reference_rows",
        "effective_weights",
        "edi",
    ]
    normalization_df = pd.DataFrame(
        normalization_sensitivity_rows,
        columns=normalization_columns,
    )
    write_table(
        normalization_df,
        output_root / "results" / "tables" / "edi_normalization_sensitivity.csv",
    )
    summary_columns = [
        "method",
        "dataset_id",
        "protocol_id",
        "normalization_id",
        "normalization_method",
        "n_rows",
        "w1_raw_min",
        "w1_raw_median",
        "w1_raw_p95",
        "w1_raw_max",
        "w1_normalized_mean",
        "fraction_clipped_low",
        "fraction_clipped_high",
        "edi_mean",
        "edi_std",
    ]
    summary_rows: list[dict[str, Any]] = []
    if not normalization_df.empty:
        for keys, group in normalization_df.groupby(
            ["method", "dataset_id", "protocol_id", "normalization_id", "normalization_method"],
            sort=True,
        ):
            raw = group["w1_shift"].to_numpy(dtype=float)
            normalized = group["w1_normalized"].to_numpy(dtype=float)
            edi_values = group["edi"].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "method": keys[0],
                    "dataset_id": keys[1],
                    "protocol_id": keys[2],
                    "normalization_id": keys[3],
                    "normalization_method": keys[4],
                    "n_rows": int(len(group)),
                    "w1_raw_min": float(np.min(raw)),
                    "w1_raw_median": float(np.median(raw)),
                    "w1_raw_p95": float(np.quantile(raw, 0.95)),
                    "w1_raw_max": float(np.max(raw)),
                    "w1_normalized_mean": float(np.mean(normalized)),
                    "fraction_clipped_low": float(np.mean(normalized <= 0.0)),
                    "fraction_clipped_high": float(np.mean(normalized >= 1.0)),
                    "edi_mean": float(np.mean(edi_values)),
                    "edi_std": float(np.std(edi_values, ddof=1)) if len(edi_values) > 1 else 0.0,
                }
            )
    write_table(
        pd.DataFrame(summary_rows, columns=summary_columns),
        output_root / "results" / "tables" / "edi_normalization_summary.csv",
    )

    rank_columns = [
        "method",
        "dataset_id",
        "protocol_id",
        "normalization_id",
        "n_models",
        "spearman_rank_agreement_with_q95",
    ]
    rank_rows: list[dict[str, Any]] = []
    if not normalization_df.empty and "q95_clip" in set(normalization_df["normalization_id"]):
        model_means = (
            normalization_df.groupby(
                ["method", "dataset_id", "protocol_id", "normalization_id", "model_name"],
                as_index=False,
            )["edi"]
            .mean()
        )
        for (method, dataset_id, protocol_id), slice_df in model_means.groupby(
            ["method", "dataset_id", "protocol_id"], sort=True
        ):
            reference = slice_df[slice_df["normalization_id"] == "q95_clip"].set_index(
                "model_name"
            )["edi"]
            for normalization_id, candidate_df in slice_df.groupby("normalization_id"):
                candidate = candidate_df.set_index("model_name")["edi"]
                common = sorted(set(reference.index).intersection(candidate.index))
                agreement = (
                    float(reference.loc[common].corr(candidate.loc[common], method="spearman"))
                    if len(common) >= 2
                    else np.nan
                )
                rank_rows.append(
                    {
                        "method": method,
                        "dataset_id": dataset_id,
                        "protocol_id": protocol_id,
                        "normalization_id": normalization_id,
                        "n_models": int(len(common)),
                        "spearman_rank_agreement_with_q95": agreement,
                    }
                )
    write_table(
        pd.DataFrame(rank_rows, columns=rank_columns),
        output_root / "results" / "tables" / "edi_normalization_rank_agreement.csv",
    )

    out_df = pd.DataFrame(rows)
    pair_keys = [
        "dataset_id",
        "protocol_id",
        "model_name",
        "seed_pair",
        "pair_type",
        "config_id_t1",
        "config_id_t2",
        "run_id_t1",
        "run_id_t2",
    ]
    matched_columns = pair_keys + [
        "n_shap_class_rows",
        "shap_tko_at_10",
        "shap_spearman_rho",
        "shap_edi",
        "permutation_tko_at_10",
        "permutation_spearman_rho",
        "permutation_edi_pi",
    ]
    if not out_df.empty:
        shap_rows = out_df[out_df["method"].astype(str) == "shap"].copy()
        permutation_rows = out_df[out_df["method"].astype(str) == "permutation"].copy()
        if not shap_rows.empty and not permutation_rows.empty:
            shap_pairs = (
                shap_rows.groupby(pair_keys, dropna=False)
                .agg(
                    n_shap_class_rows=("class_id", "size"),
                    shap_tko_at_10=("tko_at_10", "mean"),
                    shap_spearman_rho=("spearman_rho", "mean"),
                    shap_edi=("edi", "mean"),
                )
                .reset_index()
            )
            permutation_pairs = permutation_rows[
                pair_keys + ["tko_at_10", "spearman_rho", "edi_pi"]
            ].rename(
                columns={
                    "tko_at_10": "permutation_tko_at_10",
                    "spearman_rho": "permutation_spearman_rho",
                    "edi_pi": "permutation_edi_pi",
                }
            )
            matched_support = shap_pairs.merge(
                permutation_pairs,
                on=pair_keys,
                how="inner",
                validate="one_to_one",
            )
        else:
            matched_support = pd.DataFrame(columns=matched_columns)
    else:
        matched_support = pd.DataFrame(columns=matched_columns)
    write_table(
        matched_support.reindex(columns=matched_columns),
        output_root / "results" / "tables" / "matched_explainer_support.csv",
    )

    coverage_columns = [
        "dataset_id",
        "protocol_id",
        "method",
        "n_metric_rows",
        "n_run_pairs",
        "n_matched_run_pairs",
        "coverage_status",
        "cross_method_comparison_eligible",
    ]
    coverage_rows: list[dict[str, Any]] = []
    if not out_df.empty:
        matched_counts = (
            matched_support.groupby(["dataset_id", "protocol_id"], dropna=False)
            .size()
            .to_dict()
            if not matched_support.empty
            else {}
        )
        method_pair_counts: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
        for (dataset_id, protocol_id, method), group in out_df.groupby(
            ["dataset_id", "protocol_id", "method"], dropna=False
        ):
            n_pairs = int(
                len(group[["run_id_t1", "run_id_t2"]].drop_duplicates())
            )
            method_pair_counts[(str(dataset_id), str(protocol_id))][str(method)] = n_pairs

        for (dataset_id, protocol_id, method), group in out_df.groupby(
            ["dataset_id", "protocol_id", "method"], dropna=False
        ):
            run_pairs = group[["run_id_t1", "run_id_t2"]].drop_duplicates()
            matched_count = int(matched_counts.get((dataset_id, protocol_id), 0))
            coverage_status, comparison_eligible = _classify_explainer_coverage(
                method_pair_counts.get((str(dataset_id), str(protocol_id)), {}),
                matched_count,
            )
            coverage_rows.append(
                {
                    "dataset_id": dataset_id,
                    "protocol_id": protocol_id,
                    "method": method,
                    "n_metric_rows": int(len(group)),
                    "n_run_pairs": int(len(run_pairs)),
                    "n_matched_run_pairs": matched_count,
                    "coverage_status": coverage_status,
                    "cross_method_comparison_eligible": comparison_eligible,
                }
            )
    write_table(
        pd.DataFrame(coverage_rows, columns=coverage_columns),
        output_root / "results" / "tables" / "explainer_coverage_audit.csv",
    )

    if out_df.empty:
        out_df = pd.DataFrame(
            columns=[
                "method",
                "dataset_id",
                "protocol_id",
                "pair_type",
                "model_name",
                "seed",
                "seed_t1",
                "seed_t2",
                "seed_pair",
                "class_id",
                "config_id_t1",
                "config_id_t2",
                "run_id_t1",
                "run_id_t2",
                "tko_at_10",
                "spearman_rho",
                "kendall_tau",
                "sign_stability",
                "w1_shift",
                "edi",
                "edi_pi",
                "n_class_t1",
                "n_class_t2",
                "w1_ref95",
                "w1_ref95_source",
            ]
        )

    out_path = output_root / "results" / "tables" / "stability_metrics.csv"
    ensure_dirs(out_path.parent)
    write_table(out_df, out_path)
    print(f"Saved stability metrics to {out_path}")


if __name__ == "__main__":
    main()
