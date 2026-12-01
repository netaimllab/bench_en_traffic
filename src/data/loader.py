from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import read_yaml
from src.common.io import read_table


@dataclass
class DatasetSpec:
    dataset_id: str
    index_path: Path
    feature_path: Path
    id_col: str
    label_col: str
    period_col: str
    time_col: str


@dataclass
class TabularBundle:
    index_df: pd.DataFrame
    feature_df: pd.DataFrame
    id_col: str
    label_col: str
    period_col: str
    time_col: str


def load_dataset_spec(path: str | Path) -> DatasetSpec:
    cfg = read_yaml(path)
    return DatasetSpec(
        dataset_id=str(cfg["dataset_id"]),
        index_path=Path(cfg["index_path"]),
        feature_path=Path(cfg["feature_path"]),
        id_col=str(cfg.get("id_col", "sample_id")),
        label_col=str(cfg.get("label_col", "label")),
        period_col=str(cfg.get("period_col", "period")),
        time_col=str(cfg.get("time_col", "timestamp")),
    )


def load_tabular_bundle(spec: DatasetSpec) -> TabularBundle:
    index_df = read_table(spec.index_path)
    feature_df = read_table(spec.feature_path)

    required_index = {spec.id_col, spec.label_col, spec.period_col, spec.time_col}
    missing_index = required_index - set(index_df.columns)
    if missing_index:
        raise ValueError(f"Missing columns in index table: {sorted(missing_index)}")

    if spec.id_col not in feature_df.columns:
        raise ValueError(f"Feature table must include id column '{spec.id_col}'")

    if feature_df[spec.id_col].duplicated().any():
        raise ValueError(f"Feature table has duplicated ids in column '{spec.id_col}'")

    return TabularBundle(
        index_df=index_df,
        feature_df=feature_df,
        id_col=spec.id_col,
        label_col=spec.label_col,
        period_col=spec.period_col,
        time_col=spec.time_col,
    )


def maybe_initialize_cesnet_dataset(config: dict[str, Any]) -> Any:
    """
    Optional convenience wrapper for CESNET DataZoo.

    This function is intentionally lightweight and not used by the core split/
    training pipeline. It allows users to initialize a dataset object with
    a consistent config schema if `cesnet-datazoo` is available.
    """
    try:
        from cesnet_datazoo.config import AppSelection, DatasetConfig
        from cesnet_datazoo.datasets import (
            CESNET_QUIC22,
            CESNET_QUICEXT_25,
            CESNET_TLS_Year22,
        )
    except Exception as exc:
        raise RuntimeError(
            "cesnet-datazoo is not installed. Install it or use local tabular input."
        ) from exc

    dataset_registry = {
        "tls_year22": CESNET_TLS_Year22,
        "quicext25": CESNET_QUICEXT_25,
        "quic22": CESNET_QUIC22,
    }

    dataset_id = str(config["dataset_id"])
    if dataset_id not in dataset_registry:
        raise ValueError(f"Unsupported cesnet dataset_id '{dataset_id}'")

    dataset_cls = dataset_registry[dataset_id]
    dataset = dataset_cls(data_root=config["data_root"], size=config.get("size", "S"))

    app_sel_name = str(config.get("apps_selection", "TOPX_KNOWN")).upper()
    if app_sel_name not in AppSelection.__members__:
        raise ValueError(f"Invalid apps_selection '{app_sel_name}'")
    app_sel = AppSelection[app_sel_name]
    topx_kwarg: dict[str, int] = {}
    if app_sel_name == "TOPX_KNOWN":
        topx_kwarg["apps_selection_topx"] = int(config.get("apps_selection_topx", 50))

    dataset_cfg = DatasetConfig(
        dataset,
        train_period_name=config["train_period_name"],
        val_period_name=config.get("val_period_name"),
        test_period_name=config.get("test_period_name"),
        apps_selection=app_sel,
        **topx_kwarg,
        use_packet_histograms=bool(config.get("use_packet_histograms", True)),
        use_tcp_features=bool(config.get("use_tcp_features", False)),
        return_other_fields=bool(config.get("return_other_fields", True)),
    )

    dataset.set_dataset_config_and_initialize(dataset_cfg)
    return dataset
