from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_attributions_by_class(
    local_attr: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    *,
    feature_names: list[str],
    correct_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if local_attr.ndim != 2:
        raise ValueError("local_attr must be 2D")

    abs_rows: list[dict[str, float | int]] = []
    signed_rows: list[dict[str, float | int]] = []

    for c in classes:
        mask = y_true == c
        if correct_only:
            mask = mask & (y_pred == y_true)
        if int(mask.sum()) == 0:
            continue

        subset = local_attr[mask]
        abs_mean = np.mean(np.abs(subset), axis=0)
        signed_mean = np.mean(subset, axis=0)

        abs_row: dict[str, float | int] = {"class_id": int(c), "n_samples": int(mask.sum())}
        signed_row: dict[str, float | int] = {"class_id": int(c), "n_samples": int(mask.sum())}
        for feat, av, sv in zip(feature_names, abs_mean, signed_mean):
            abs_row[feat] = float(av)
            signed_row[feat] = float(sv)

        abs_rows.append(abs_row)
        signed_rows.append(signed_row)

    abs_df = pd.DataFrame(abs_rows)
    signed_df = pd.DataFrame(signed_rows)
    return abs_df, signed_df
