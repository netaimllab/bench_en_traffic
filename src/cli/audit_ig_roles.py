"""Read-only numerical audit of saved IG arrays, including both S2 endpoints.

Write diagnostics to a NEW directory outside the preserved experiment root.
No fitted model, split, attribution, or historical runtime file is rewritten.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.cli.run_explain import _cap_samples, _resolve_path, _sample_per_class
from src.common.config import read_yaml
from src.common.io import (
    build_feature_lookup, get_configured_feature_columns,
    join_manifest_with_features, read_table,
)
from src.explainers.ig_audit import bind_role, diagnose_role, sha256, validate_roles


def require_sample_identity(sampled: pd.DataFrame, stored: pd.DataFrame,
                            predictions: np.ndarray) -> None:
    for field in ("sample_id", "label"):
        if sampled[field].astype(str).tolist() != stored[field].astype(str).tolist():
            raise ValueError(f"Saved IG {field} does not match reconstructed rows in order")
    if list(map(str, predictions)) != stored["y_pred"].astype(str).tolist():
        raise ValueError("Saved IG targets differ from the preserved model predictions")


def audit(config: Path, destination: Path) -> dict:
    exp = read_yaml(config)
    dataset = read_yaml(exp["dataset_config"])
    root = Path(exp["output_root"]).resolve()
    destination = destination.resolve()
    if destination == root or root in destination.parents:
        raise ValueError("Audit output must be outside the frozen experiment root")
    destination.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    inputs: dict[str, dict] = {}

    def register(path: Path) -> None:
        path = path.resolve()
        if str(path) not in inputs:
            before = path.stat()
            checksum = sha256(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Input changed while hashing: {path}")
            inputs[str(path)] = {
                "sha256": checksum, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns,
            }

    rows, reports, issues = [], [], []
    try:
        register(config)
        register(Path(exp["dataset_config"]))
        for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
            register(path)
        predictive_path = root / "results/tables/predictive_metrics.csv"
        runtime_path = root / "results/tables/explainer_runtime.csv"
        register(predictive_path)
        register(runtime_path)
        predictive, runtime = read_table(predictive_path), read_table(runtime_path)
        expected = len(exp["allowed_config_ids"]) * len(exp["seed_list"])
        expected_pairs = {(str(c), int(s)) for c in exp["allowed_config_ids"] for s in exp["seed_list"]}
        if (len(predictive) != expected or predictive.run_id.duplicated().any()
                or set(zip(predictive.config_id.astype(str), predictive.seed.astype(int))) != expected_pairs):
            raise ValueError("Predictive coverage does not match the configured run matrix")
        if (len(runtime) != expected or runtime.run_id.duplicated().any()
                or set(runtime.run_id) != set(predictive.run_id)
                or not runtime.attribution_method.eq("integrated_gradients").all()):
            raise ValueError("IG runtime coverage does not match predictive runs")
        if not predictive.set_index("run_id").protocol_id.sort_index().equals(
            runtime.set_index("run_id").protocol_id.sort_index()
        ):
            raise ValueError("IG runtime/predictive protocols differ")
        explain, gates = exp["explain"], exp["integrated_gradients_audit"]
        steps = int(explain["integrated_gradients_steps"])
        if not runtime.ig_steps.eq(steps).all():
            raise ValueError("Saved IG step counts differ from the configured audit steps")
        feature_path = Path(dataset["feature_path"])
        print("Hashing preserved feature input before loading", flush=True)
        register(feature_path)
        features = read_table(feature_path)
        columns = get_configured_feature_columns(features, dataset)
        lookup = build_feature_lookup(features, id_col=dataset.get("id_col", "sample_id"), feature_cols=columns)
        del features
        for _, run in predictive.sort_values("run_id").iterrows():
            run_id, seed, protocol = str(run.run_id), int(run.seed), str(run.protocol_id)
            directory = root / "results/checkpoints/explanations" / run_id
            manifest_path = _resolve_path(root, str(run.manifest))
            sidecar = manifest_path.with_suffix(".explain.parquet")
            model_path = root / "artifacts/models" / f"{run_id}.joblib"
            pre_path = root / "artifacts/preproc" / f"{run_id}.joblib"
            for path in (manifest_path, sidecar, model_path, pre_path):
                register(path)
            model, pre = joblib.load(model_path), joblib.load(pre_path)
            if list(pre.columns_) != columns:
                raise ValueError(f"Feature order differs from fitted preprocessor: {run_id}")
            if not getattr(model, "deterministic", False):
                raise ValueError(f"Deterministic inference is not configured: {run_id}")
            merged, attr = [join_manifest_with_features(
                read_table(path), lookup, manifest_id_col="sample_id",
                feature_id_col=dataset.get("id_col", "sample_id"),
            ) for path in (manifest_path, sidecar)]
            background_rows = _cap_samples(
                merged[merged.role.eq("train")].copy(), label_col="label",
                max_samples=int(explain["background_max_samples"]), seed=seed,
            )
            background = pre.transform(background_rows[columns])
            report = {"schema_version": 1, "run_id": run_id, "roles": {}}
            roles = ("test", "train") if protocol == "S2_forward_time" else ("test",)
            for role in roles:
                suffix = "_train" if role == "train" else ""
                local_path = directory / f"local_ig{suffix}.npy"
                meta_path = directory / f"local_ig_meta{suffix}.csv"
                register(local_path)
                register(meta_path)
                sampled = _sample_per_class(
                    attr[attr.role.eq(role)].copy(), label_col="label",
                    n_per_class=int(explain["n_per_class"]), seed=seed,
                )
                x = pre.transform(sampled[columns])
                stored = read_table(meta_path)
                require_sample_identity(sampled, stored, model.predict(x))
                coverage = stored.label.nunique() / int(dataset["label_policy"]["expected_classes"])
                if coverage < float(gates["min_sampled_class_coverage"]):
                    raise ValueError(f"Insufficient sampled class coverage: {run_id}/{role}")
                record = diagnose_role(
                    model, x, np.load(local_path), background=background,
                    target_indices=model.predict_class_indices(x), steps=steps,
                    batch_size=int(explain["integrated_gradients_batch_size"]),
                    n_repeat=int(gates["min_repeatability_samples"]),
                )
                record.update({"sample_ids_and_targets_match": True,
                               "n_background": len(background_rows), "class_coverage": coverage})
                report["roles"][role] = bind_role(record, directory, role)
                rows.append({"run_id": run_id, "protocol_id": protocol, "role": role, **record})
                print(json.dumps(rows[-1]), flush=True)
            issues.extend(validate_roles(report, run_id=run_id, protocol=protocol,
                                         directory=directory, gates=gates, steps=steps))
            (destination / f"{run_id}.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
            del model, pre, merged, attr, background
            gc.collect()
        # A hash-bound inventory plus end-of-audit stat check detects concurrent changes.
        for name, info in inputs.items():
            stat = Path(name).stat()
            if (stat.st_size, stat.st_mtime_ns) != (info["bytes"], info["mtime_ns"]):
                issues.append(f"Input changed during audit: {name}")
    except Exception as exc:
        issues.append(f"{type(exc).__name__}: {exc}")
    pd.DataFrame(rows).to_csv(destination / "ig_role_diagnostics.csv", index=False)
    summary = {
        "status": "failed" if issues else "passed", "issues": issues,
        "started_utc": started, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "source_root": str(root),
        "classifier_runs_checked": len(reports), "attribution_roles_checked": len(rows),
        "scope": "saved arrays, all test roles and both S2 endpoints; first ten rows repeated",
        "gates": exp.get("integrated_gradients_audit", {}),
        "max_completeness_error": max((r["max_completeness_error"] for r in rows), default=None),
        "max_repeatability_abs_difference": max((r["repeatability_max_abs_difference"] for r in rows), default=None),
        "inputs": inputs,
    }
    (destination / "ig_role_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.config, args.output_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
