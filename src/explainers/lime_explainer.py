from __future__ import annotations

from typing import Any

import numpy as np


def compute_lime_local_importance(
    model: Any,
    x_train: np.ndarray,
    x_samples: np.ndarray,
    *,
    feature_names: list[str],
    class_names: list[str] | None = None,
    num_samples: int = 5000,
    random_state: int = 42,
) -> np.ndarray:
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as exc:
        raise RuntimeError("lime is required for LIME explanations") from exc

    explainer = LimeTabularExplainer(
        training_data=x_train,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        random_state=random_state,
    )

    local = np.zeros((x_samples.shape[0], len(feature_names)), dtype=float)
    for i, row in enumerate(x_samples):
        exp = explainer.explain_instance(
            row,
            model.predict_proba,
            num_features=len(feature_names),
            num_samples=num_samples,
        )
        # Use as_map() which returns {class_label: [(feat_idx, weight), ...]}
        # to avoid LIME's condition-string formatting in as_list().
        pred_label = int(model.predict(row.reshape(1, -1))[0])
        label_map = exp.as_map()
        if pred_label in label_map:
            for feat_idx, weight in label_map[pred_label]:
                if 0 <= feat_idx < len(feature_names):
                    local[i, feat_idx] = float(weight)
        elif label_map:
            # Fallback: use the first available class explanation
            first_key = next(iter(label_map))
            for feat_idx, weight in label_map[first_key]:
                if 0 <= feat_idx < len(feature_names):
                    local[i, feat_idx] = float(weight)
    return local
