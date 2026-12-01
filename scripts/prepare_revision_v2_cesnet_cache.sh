#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SOURCE_ROOT="${CESNET_SOURCE_ROOT:-data/raw/cesnet}"
CACHE_ROOT="${CESNET_V2_CACHE_ROOT:-data/revision_v2/cesnet_cache}"
if [[ -x "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
else
  PYTHON_BIN="python3"
fi

prepare_dataset() {
  local key="$1"
  local bucket="$2"
  local size="$3"
  local filename="$4"
  local src="$SOURCE_ROOT/$size/$filename"
  local dst_dir="$CACHE_ROOT/$key/$size"
  local dst="$dst_dir/$filename"
  local map="$dst_dir/servicemap.csv"
  local map_tmp="$map.tmp.$$"

  if [[ ! -s "$src" ]]; then
    echo "ERROR: source HDF5 is missing or empty: $src" >&2
    return 1
  fi

  mkdir -p "$dst_dir"
  if [[ -e "$dst" || -L "$dst" ]]; then
    if [[ "$(readlink -f "$dst")" != "$(readlink -f "$src")" ]]; then
      echo "ERROR: existing cache database does not point to $src: $dst" >&2
      return 1
    fi
  else
    ln -s "$(readlink -f "$src")" "$dst"
  fi

  trap 'rm -f "$map_tmp"' RETURN
  curl --fail --location --silent --show-error \
    --retry 10 --retry-delay 5 --retry-all-errors \
    "https://liberouter.org/datazoo/download?bucket=$bucket&file=servicemap.csv" \
    --output "$map_tmp"
  test -s "$map_tmp"
  mv "$map_tmp" "$map"
  trap - RETURN

  echo "Prepared $key ($size): $dst"
}

prepare_dataset tls_year22 cesnet-tls-year22 S CESNET-TLS-Year22-S.h5
prepare_dataset quicext25 cesnet-quicext-25 S CESNET-QUICEXT-25-S.h5
prepare_dataset quic22 cesnet-quic22 XS CESNET-QUIC22-XS.h5

"$PYTHON_BIN" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import tables as tb
from cesnet_datazoo.datasets.cesnet_dataset import is_background_app
from cesnet_datazoo.datasets.metadata import dataset_metadata

root = Path(os.environ.get("CESNET_V2_CACHE_ROOT", "data/revision_v2/cesnet_cache"))
policy = json.loads(
    Path("configs/datasets/label_policies/reference_period_fixed_classes.json").read_text()
)
datasets = {
    "tls_year22": ("CESNET-TLS-Year22", "S", "CESNET-TLS-Year22-S.h5"),
    "quicext25": ("CESNET-QUICEXT-25", "S", "CESNET-QUICEXT-25-S.h5"),
    "quic22": ("CESNET-QUIC22", "XS", "CESNET-QUIC22-XS.h5"),
}

for key, (metadata_name, size, filename) in datasets.items():
    directory = root / key / size
    database = directory / filename
    servicemap = directory / "servicemap.csv"
    with tb.open_file(database, mode="r"):
        pass
    tags = [
        str(value)
        for value in pd.read_csv(servicemap, index_col="Tag").index
        if not is_background_app(str(value))
    ]
    expected = dataset_metadata.load_metadata(metadata_name).application_count
    if len(tags) != expected:
        raise SystemExit(
            f"{key}: servicemap has {len(tags)} non-background apps; metadata expects {expected}"
        )
    missing = sorted(set(policy[key]["known_apps"]) - set(tags))
    if missing:
        raise SystemExit(f"{key}: frozen classes absent from servicemap: {missing}")
    print(
        f"VALID {key}: HDF5 opens; servicemap apps={len(tags)}; "
        f"frozen classes={len(policy[key]['known_apps'])}"
    )
PY
