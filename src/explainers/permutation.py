from __future__ import annotations

import os
from typing import Any

import numpy as np
from sklearn.inspection import permutation_importance


def compute_permutation_importance(
    model: Any,
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int | None = None,
) -> np.ndarray:
    if n_jobs is None:
        raw = os.getenv("NETXAI_PERM_N_JOBS", "").strip()
        if raw:
            try:
                n_jobs = int(raw)
            except ValueError:
                n_jobs = 1
        else:
            # Safe-by-default to avoid OOM/process storms on large-core systems.
            n_jobs = 1
    if int(n_jobs) == 0:
        n_jobs = 1

    result = permutation_importance(
        model,
        x,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=int(n_jobs),
    )
    return result.importances_mean
