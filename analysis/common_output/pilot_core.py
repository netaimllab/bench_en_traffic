"""Select cohorts and compare attributions to class probabilities across model families."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

MODELS = ("xgboost", "lightgbm", "random_forest", "logistic_regression")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def order_ids(ids, seed):
    ids = list(map(str, ids))
    require(len(ids) == len(set(ids)), "Duplicate sample IDs")
    return sorted(ids, key=lambda x: (hashlib.sha256(f"{seed}:{x}".encode()).digest(), x))


def select_classes(support):
    require(set(support) == set(range(50)), "Support must contain exactly the 50 encoded classes")
    require(all(isinstance(v, (int, np.integer)) and v >= 0 for v in support.values()), "Invalid support")
    ordered = sorted(support, key=lambda c: (support[c], c))
    zeros = [c for c in ordered if support[c] == 0]
    positive = [c for c in ordered if support[c] > 0]
    if zeros:
        require(len(positive) >= 3, "Cannot form three positive support strata")
        strata = [list(s) for s in np.array_split(positive, 3)]
        return [zeros[0]] + [int(s[(len(s) - 1) // 2]) for s in strata]
    strata = [list(s) for s in np.array_split(ordered, 4)]
    return [int(s[(len(s) - 1) // 2]) for s in strata]


def select_cohorts(manifest, extraction, classes, seed=11022, per_class=2, background_size=32):
    for name, frame in (("manifest", manifest), ("extraction", extraction)):
        require(not frame.sample_id.duplicated().any(), f"Duplicate {name} IDs")
        require(set(frame.role) == {"train", "val", "test"}, f"Unexpected {name} roles")
    role_ids = {r: set(manifest.loc[manifest.role.eq(r), "sample_id"]) for r in ("train", "val", "test")}
    train = manifest[manifest.role.eq("train")]
    require(set(train.label) == set(range(50)), "Background role lacks selected label universe")
    queues = {int(c): order_ids(g.sample_id, seed) for c, g in train.groupby("label")}
    # Shuffle the class traversal deterministically; do not privilege low numeric labels.
    class_order = list(map(int, order_ids(map(str, range(50)), seed)))
    background = []
    while len(background) < background_size:
        advanced = False
        for c in class_order:
            if queues[c] and len(background) < background_size:
                background.append(queues[c].pop(0))
                advanced = True
        require(advanced, "Insufficient background rows")
    selected, shortfalls = [], []
    for role in ("train", "test"):
        candidates = extraction[extraction.role.eq(role)]
        for cls in classes:
            available = candidates[candidates.label.eq(cls)]
            # Both arms exclude all fitted training/validation IDs and the background.
            excluded = role_ids["train"] | role_ids["val"] | set(background)
            if role == "train":
                excluded |= role_ids["test"]
            ids = order_ids(available.loc[~available.sample_id.isin(excluded), "sample_id"], seed)
            chosen = ids[:per_class]
            shortfalls.append({"role": role, "class_id": cls, "available_n": len(ids),
                               "selected_n": len(chosen), "requested_n": per_class})
            selected.extend({"sample_id": x, "label": cls, "role": role} for x in chosen)
    evaluation = pd.DataFrame(selected, columns=["sample_id", "label", "role"])
    require(not evaluation.sample_id.duplicated().any(), "Evaluation endpoints overlap")
    bg = manifest.set_index("sample_id").loc[background].reset_index()
    return evaluation, bg, shortfalls


def validate_probabilities(values, n, classes, tol=1e-7):
    values = np.asarray(values, dtype=float)
    require(values.shape == (n, classes), "Probability shape mismatch")
    require(np.isfinite(values).all(), "Nonfinite probabilities")
    require((values >= -tol).all() and (values <= 1 + tol).all(), "Probability outside [0,1]")
    require(np.max(np.abs(values.sum(axis=1) - 1), initial=0) <= 1e-5, "Probabilities do not sum to one")
    return values


class ProbabilityPipeline:
    def __init__(self, model, preprocessor, features, labels):
        require(list(preprocessor.columns_) == list(features), "Preprocessor feature order differs")
        require(len(set(features)) == len(features), "Duplicate feature names")
        self.model, self.preprocessor = model, preprocessor
        self.features, self.labels = list(features), list(labels)
        actual = list(model.classes_)
        require(len(set(actual)) == len(actual) and set(actual) == set(labels), "Model class map mismatch")
        self.class_indices = [actual.index(c) for c in labels]
        self.calls = self.rows = 0

    def __call__(self, raw):
        x = np.asarray(raw, dtype=float)
        require(x.ndim == 2 and x.shape[1] == len(self.features), "Raw feature shape mismatch")
        require(not np.isinf(x).any(), "Infinite raw input")
        transformed = self.preprocessor.transform(pd.DataFrame(x, columns=self.features))
        p = validate_probabilities(self.model.predict_proba(transformed), len(x), len(self.labels))
        self.calls += 1
        self.rows += len(x)
        return p[:, self.class_indices]


def validate_attributions(values, base, predictions, background_prediction, tol=1e-5):
    values, base = np.asarray(values), np.asarray(base)
    require(values.ndim == 3, "Expected observation/feature/class tensor")
    require(base.shape == predictions.shape == (values.shape[0], values.shape[2]), "Class-axis shape mismatch")
    require(np.isfinite(values).all() and np.isfinite(base).all(), "Nonfinite attributions")
    residual = float(np.max(np.abs(base + values.sum(axis=1) - predictions), initial=0))
    base_error = float(np.max(np.abs(base - background_prediction), initial=0))
    class_sum = float(np.max(np.abs(values.sum(axis=2)), initial=0))
    require(residual <= tol, "Additivity check failed")
    require(base_error <= tol, "Background expectation differs")
    require(class_sum <= tol, "Attribution class sums are not zero")
    return {"maximum_additivity_error": residual, "maximum_background_error": base_error,
            "maximum_featurewise_class_sum_error": class_sum}


def explain_rows(function, background, raw, ids, cycles, seed):
    import shap
    require(isinstance(cycles, int) and cycles > 0, "Invalid permutation budget")
    require(len(ids) == len(raw) and len(set(ids)) == len(ids), "Invalid attribution IDs")
    masker = shap.maskers.Independent(background, max_samples=len(background))
    require(np.array_equal(masker.data, background, equal_nan=True), "Masker changed background")
    predictions = function(raw)
    bg_prediction = function(background).mean(axis=0)
    values, bases, records = [], [], []
    for x, identifier in zip(raw, ids):
        varying = int((~masker.invariants(x).all(axis=0)).sum())
        evaluations = cycles * (2 * varying + 1)
        row_seed = int.from_bytes(hashlib.sha256(f"{seed}:{identifier}".encode()).digest()[:4], "big")
        explainer = shap.PermutationExplainer(function, masker, link=shap.links.identity,
                                             seed=row_seed, feature_names=function.features)
        before_calls, before_rows, started = function.calls, function.rows, time.monotonic()
        result = explainer(np.asarray([x]), max_evals=evaluations, batch_size=256, silent=True)
        require(result.values.shape == (1, len(function.features), len(function.labels)), "Unexpected SHAP axes")
        values.append(result.values[0])
        bases.append(result.base_values[0])
        records.append({"sample_id": identifier, "varying_features": varying, "max_evals": evaluations,
                        "effective_cycles": cycles if varying else 0, "degenerate_constant_input": varying == 0,
                        "row_seed": row_seed, "model_calls": function.calls - before_calls,
                        "model_evaluation_rows": function.rows - before_rows,
                        "seconds": time.monotonic() - started})
    values, bases = np.asarray(values), np.asarray(bases)
    numerical = validate_attributions(values, bases, predictions, bg_prediction)
    return values, bases, predictions, records, numerical


def rank_comparison(a, b, k=10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(a.shape == b.shape and a.ndim == 1 and len(a) >= k, "Invalid rank vectors")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite rank vectors")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"rho": None, "tko": None, "rank_score": None, "status": "undefined_constant_vector"}
    first, second = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable")
    tko = len(set(first[:k]) & set(second[:k])) / k
    rho = float(spearmanr(a, b).statistic)
    return {"rho": rho, "tko": tko, "rank_score": ((1 - tko) + (1 - rho) / 2) / 2,
            "top_k_boundary_tie": bool((k < len(a) and a[first[k-1]] == a[first[k]]) or
                                       (k < len(b) and b[second[k-1]] == b[second[k]])),
            "status": "defined"}


def components(a, b):
    if not len(a) or not len(b):
        return {"status": "missing_support", "rank_score": None, "w1": None, "sign_stability": None}
    result = rank_comparison(np.abs(a).mean(axis=0), np.abs(b).mean(axis=0))
    sa, sb = a.mean(axis=0), b.mean(axis=0)
    active = np.maximum(np.abs(sa), np.abs(sb)) >= 1e-6
    result.update({"w1": float(np.mean([wasserstein_distance(x, y) for x, y in zip(a.T, b.T)])),
                   "sign_stability": float(np.mean(np.sign(sa[active]) == np.sign(sb[active]))) if active.any() else None,
                   "sign_eligible_features": int(active.sum()), "sign_dead_zone": 1e-6,
                   "n_reference": len(a), "n_test": len(b)})
    return result
