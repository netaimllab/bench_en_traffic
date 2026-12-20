#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${1:?Usage: scripts/run_sanity_supplement.sh <supplement-config.yaml>}"
if [[ ! -f "$CONFIG" ]]; then
    echo "Randomization check configuration not found: $CONFIG" >&2
    exit 2
fi

export NETXAI_MODEL_N_JOBS="${NETXAI_MODEL_N_JOBS:-1}"
export NETXAI_PERM_N_JOBS="${NETXAI_PERM_N_JOBS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

readarray -t ROOTS < <(python - "$CONFIG" <<'PY'
import sys
from pathlib import Path

import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
sanity = config.get("sanity", {}) or {}
print(Path(config["output_root"]).resolve())
print(Path(sanity["source_output_root"]).resolve())
PY
)
OUTPUT_ROOT="${ROOTS[0]}"
SOURCE_OUTPUT_ROOT="${ROOTS[1]}"
STATE_DIR="$OUTPUT_ROOT/.pipeline"
LOG_DIR="$OUTPUT_ROOT/logs"
PROVENANCE_DIR="$OUTPUT_ROOT/provenance"
mkdir -p "$STATE_DIR" "$LOG_DIR" "$PROVENANCE_DIR"

if ! grep -Rqs '^status=0$' "$SOURCE_OUTPUT_ROOT/provenance"/run_status*.txt; then
    echo "The source run has no record of successful completion." >&2
    exit 3
fi

mapfile -t CONFIG_DEPENDENCIES < <(python - "$CONFIG" <<'PY'
import sys
from pathlib import Path

import yaml

config = Path(sys.argv[1])
cfg = yaml.safe_load(config.read_text()) or {}
paths = {config}
value = cfg.get("dataset_config")
if value:
    paths.add(Path(value))
for value in cfg.get("model_configs", []) or []:
    paths.add(Path(value))
for path in sorted(paths, key=lambda item: str(item)):
    if not path.is_file():
        raise SystemExit(f"Fingerprint dependency is missing: {path}")
    print(path)
PY
)

FINGERPRINT="$({
    find src -type f -name '*.py' -print
    printf '%s\n' scripts/run_sanity_supplement.sh
    printf '%s\n' "${CONFIG_DEPENDENCIES[@]}"
} | sort -u | xargs sha256sum | sha256sum | cut -d' ' -f1)"
FINGERPRINT_PATH="$PROVENANCE_DIR/source_config_fingerprint.sha256"
if [[ -f "$FINGERPRINT_PATH" ]]; then
    PREVIOUS_FINGERPRINT="$(tr -d '[:space:]' < "$FINGERPRINT_PATH")"
    if [[ -n "$PREVIOUS_FINGERPRINT" && "$PREVIOUS_FINGERPRINT" != "$FINGERPRINT" ]]; then
        echo "The code or settings changed. Use a new directory for the randomization checks." >&2
        echo "Existing: $PREVIOUS_FINGERPRINT" >&2
        echo "Current:  $FINGERPRINT" >&2
        exit 4
    fi
fi
printf '%s\n' "$FINGERPRINT" > "$FINGERPRINT_PATH"

python --version > "$PROVENANCE_DIR/python_version.txt" 2>&1
python -m pip freeze > "$PROVENANCE_DIR/pip_freeze.txt"
nvidia-smi -q > "$PROVENANCE_DIR/nvidia_smi.txt" 2>&1 || true

python - "$CONFIG" > "$PROVENANCE_DIR/source_input_files.txt" <<'PY'
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.cli.run_sanity import _complete_sanity_run_ids, _pick_run_subset

cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
sanity = cfg.get("sanity", {}) or {}
source = Path(sanity["source_output_root"]).resolve()
predictive_path = source / "results/tables/predictive_metrics.csv"
resume_path = Path(sanity["resume_from_path"]).resolve()
predictive = pd.read_csv(predictive_path)
representatives = set(sanity.get("representative_config_ids", []))
if representatives:
    predictive = predictive[
        predictive["config_id"].astype(str).isin(representatives)
    ].copy()
selected = _pick_run_subset(predictive, int(sanity["max_runs"]))
existing = pd.read_csv(resume_path)
complete = _complete_sanity_run_ids(existing)
missing = selected[~selected["run_id"].astype(str).isin(complete)]

paths = {predictive_path, resume_path}
for _, row in missing.iterrows():
    run_id = str(row["run_id"])
    manifest = Path(str(row["manifest"]))
    if not manifest.is_absolute():
        manifest = (
            manifest.resolve()
            if manifest.exists()
            else (source / manifest).resolve()
        )
    paths.update(
        {
            manifest,
            source / "artifacts/models" / f"{run_id}.joblib",
            source / "artifacts/preproc" / f"{run_id}.joblib",
            source
            / "results/checkpoints/explanations"
            / run_id
            / "global_permutation.csv",
        }
    )
for path in sorted(paths, key=lambda item: str(item)):
    if not path.is_file():
        raise SystemExit(f"Required source input is missing: {path}")
    print(path)
PY

while IFS= read -r path; do
    sha256sum "$path"
done < "$PROVENANCE_DIR/source_input_files.txt" \
    > "$PROVENANCE_DIR/source_input_sha256.txt"

STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STATUS_PATH="$PROVENANCE_DIR/run_status.txt"
SANITY_LOG="$LOG_DIR/sanity_supplement.log"
AUDIT_LOG="$LOG_DIR/sanity_audit.log"

set +e
/usr/bin/time -v -o "$PROVENANCE_DIR/sanity_resource_usage.txt" \
    python -m src.cli.run_sanity --config "$CONFIG" \
    2>&1 | tee -a "$SANITY_LOG"
SANITY_STATUS="${PIPESTATUS[0]}"
set -e
if [[ "$SANITY_STATUS" -ne 0 ]]; then
    printf 'status=%s\nstarted_utc=%s\nended_utc=%s\nfingerprint=%s\n' \
        "$SANITY_STATUS" "$STARTED_UTC" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$FINGERPRINT" > "$STATUS_PATH"
    exit "$SANITY_STATUS"
fi
touch "$STATE_DIR/sanity.$FINGERPRINT.done"

set +e
python -m src.cli.audit_sanity_outputs --config "$CONFIG" \
    2>&1 | tee -a "$AUDIT_LOG"
AUDIT_STATUS="${PIPESTATUS[0]}"
set -e
if [[ "$AUDIT_STATUS" -ne 0 ]]; then
    printf 'status=%s\nstarted_utc=%s\nended_utc=%s\nfingerprint=%s\n' \
        "$AUDIT_STATUS" "$STARTED_UTC" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$FINGERPRINT" > "$STATUS_PATH"
    exit "$AUDIT_STATUS"
fi
touch "$STATE_DIR/sanity_audit.$FINGERPRINT.done"

printf 'status=0\nstarted_utc=%s\nended_utc=%s\nfingerprint=%s\nsource_output_root=%s\n' \
    "$STARTED_UTC" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$FINGERPRINT" \
    "$SOURCE_OUTPUT_ROOT" > "$STATUS_PATH"
echo "Randomization checks complete: $OUTPUT_ROOT"
