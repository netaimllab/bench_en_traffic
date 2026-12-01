from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def _resolve_class_labels(y_prob: np.ndarray, class_labels: np.ndarray | None) -> np.ndarray:
    n_classes = int(y_prob.shape[1])
    if class_labels is None:
        return np.arange(n_classes)
    labels = np.asarray(class_labels)
    if labels.ndim != 1 or len(labels) != n_classes:
        raise ValueError(
            f"class_labels must be 1D with length equal to y_prob.shape[1] ({n_classes}), "
            f"got shape {labels.shape}"
        )
    return labels


def _encode_labels(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    return np.array([class_to_idx.get(cls, -1) for cls in y], dtype=int)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    class_labels: np.ndarray | None = None,
    n_bins: int = 15,
) -> float:
    if y_prob.ndim != 2:
        return float("nan")

    classes = _resolve_class_labels(y_prob, class_labels)
    pred_conf = y_prob.max(axis=1)
    pred_cls_idx = y_prob.argmax(axis=1)
    pred_cls = classes[pred_cls_idx]
    true_acc = (pred_cls == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (pred_conf >= lo) & (pred_conf < hi if i < n_bins - 1 else pred_conf <= hi)
        if mask.sum() == 0:
            continue
        conf = pred_conf[mask].mean()
        acc = true_acc[mask].mean()
        ece += abs(acc - conf) * (mask.sum() / max(n, 1))
    return float(ece)


def multiclass_brier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    class_labels: np.ndarray | None = None,
) -> float:
    if y_prob.ndim != 2:
        return float("nan")

    n, n_classes = y_prob.shape
    classes = _resolve_class_labels(y_prob, class_labels)
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    y_idx = np.array([class_to_idx.get(cls, -1) for cls in y_true], dtype=int)
    if (y_idx < 0).any():
        return float("nan")

    y_onehot = np.zeros((n, n_classes), dtype=float)
    y_onehot[np.arange(n), y_idx] = 1.0
    return float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))


def compute_predictive_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    class_labels: np.ndarray | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }

    if y_prob is None:
        metrics.update(
            {
                "auroc_ovr": float("nan"),
                "auroc_ovr_n_classes": 0.0,
                "ece": float("nan"),
                "brier": float("nan"),
            }
        )
        return metrics

    classes = _resolve_class_labels(y_prob, class_labels)
    y_idx = _encode_labels(np.asarray(y_true), classes)
    n_auc_classes = 0
    if y_prob.shape[1] < 2 or np.unique(y_idx[y_idx >= 0]).size < 2 or (y_idx < 0).any():
        metrics["auroc_ovr"] = float("nan")
    else:
        try:
            per_class_auc = []
            for class_index, class_label in enumerate(classes):
                binary_target = (np.asarray(y_true) == class_label).astype(int)
                if np.unique(binary_target).size < 2:
                    continue
                per_class_auc.append(
                    float(roc_auc_score(binary_target, y_prob[:, class_index]))
                )
            n_auc_classes = len(per_class_auc)
            metrics["auroc_ovr"] = (
                float(np.mean(per_class_auc)) if per_class_auc else float("nan")
            )
        except Exception:
            metrics["auroc_ovr"] = float("nan")
            n_auc_classes = 0
    metrics["auroc_ovr_n_classes"] = float(n_auc_classes)

    metrics["ece"] = expected_calibration_error(y_true, y_prob, class_labels=class_labels)
    metrics["brier"] = multiclass_brier(y_true, y_prob, class_labels=class_labels)
    return metrics
