#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -x "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x ".venv/bin/python" ]]; then
  PYTHON_BIN=".venv/bin/python"
else
  PYTHON_BIN="python3"
fi

OVERWRITE=0
DATASETS=()
while (($#)); do
  case "$1" in
    --overwrite) OVERWRITE=1 ;;
    tls_year22|quicext25|quic22) DATASETS+=("$1") ;;
    *)
      echo "Usage: $0 [--overwrite] [tls_year22] [quicext25] [quic22]" >&2
      exit 2
      ;;
  esac
  shift
done
if ((${#DATASETS[@]} == 0)); then
  DATASETS=(tls_year22 quicext25 quic22)
fi

mkdir -p revision_runs/v2/data_exports
exec 9>revision_runs/v2/data_exports/.export.lock
if ! flock -n 9; then
  echo "ERROR: another revision-v2 export process holds the export lock" >&2
  exit 1
fi

bash scripts/prepare_revision_v2_cesnet_cache.sh

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
batch_dir="revision_runs/v2/data_exports/$timestamp"
mkdir -p "$batch_dir"
printf '%s\n' "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$batch_dir/batch.status"
source_files=(
  scripts/export_cesnet_tabular.py
  scripts/prepare_revision_v2_cesnet_cache.sh
  scripts/export_revision_v2_datasets.sh
  src/cli/revision_preflight.py
  configs/datasets/tls_year22.yaml
  configs/datasets/quicext25.yaml
  configs/datasets/quic22.yaml
  configs/datasets/label_policies/reference_period_fixed_classes.json
)
sha256sum "${source_files[@]}" > "$batch_dir/source_sha256.txt"

for dataset in "${DATASETS[@]}"; do
  config="configs/datasets/$dataset.yaml"
  log="$batch_dir/$dataset.log"
  status="$batch_dir/$dataset.status"
  printf '%s\n' "running $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status"
  args=(
    "$PYTHON_BIN" scripts/export_cesnet_tabular.py
    --dataset-config "$config"
    --output-root .
  )
  if ((OVERWRITE)); then
    args+=(--overwrite)
  fi

  echo "=== Exporting $dataset ===" | tee "$log"
  set +e
  "${args[@]}" 2>&1 | tee -a "$log"
  rc=${PIPESTATUS[0]}
  set -e
  if ((rc != 0)); then
    printf '%s\n' "failed rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status"
    exit "$rc"
  fi

  "$PYTHON_BIN" -m src.cli.revision_preflight \
    --dataset-config "$config" \
    > "$batch_dir/$dataset.validation.json"
  printf '%s\n' "passed $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$status"
done

sha256sum "${source_files[@]}" > "$batch_dir/source_sha256.final.txt"
if ! cmp -s "$batch_dir/source_sha256.txt" "$batch_dir/source_sha256.final.txt"; then
  printf '%s\n' "failed source_changed $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$batch_dir/batch.status"
  echo "ERROR: export source or configuration changed during the batch" >&2
  exit 1
fi
printf '%s\n' "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$batch_dir/batch.status"
echo "All requested exports passed: $batch_dir"
