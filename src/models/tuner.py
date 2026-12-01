from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from src.models.trainer import _build_model


def tune_model_with_optuna(
    *,
    model_name: str,
    search_space: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_trials: int,
) -> dict[str, Any]:
    try:
        import optuna
    except Exception as exc:
        raise RuntimeError("optuna is required for hyperparameter tuning") from exc

    def suggest(trial: "optuna.Trial", key: str, spec: Any) -> Any:
        if isinstance(spec, list):
            return trial.suggest_categorical(key, spec)
        if isinstance(spec, dict):
            kind = spec.get("type", "float")
            if kind == "int":
                return trial.suggest_int(key, int(spec["low"]), int(spec["high"]), step=int(spec.get("step", 1)))
            if kind == "float":
                return trial.suggest_float(
                    key,
                    float(spec["low"]),
                    float(spec["high"]),
                    log=bool(spec.get("log", False)),
                )
            if kind == "categorical":
                return trial.suggest_categorical(key, spec["choices"])
        return spec

    def objective(trial: "optuna.Trial") -> float:
        params = {k: suggest(trial, k, v) for k, v in search_space.items()}
        model = _build_model(model_name, params, seed)
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        return f1_score(y_val, pred, average="macro")

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params
