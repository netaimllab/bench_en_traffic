#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SOURCE_ROOT="${1:?Usage: run_edi_q95_recalibration.sh <source-root> <config> [calibration-root] [sanity-root]}"
CONFIG="${2:?Usage: run_edi_q95_recalibration.sh <source-root> <config> [calibration-root] [sanity-root]}"
CALIBRATION_ROOT="${3:-$SOURCE_ROOT}"
SANITY_ROOT="${4:-$SOURCE_ROOT}"

TARGET_ROOT="$(python - "$CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml
print(Path((yaml.safe_load(Path(sys.argv[1]).read_text()) or {})["output_root"]).resolve())
PY
)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
STATUS="$TARGET_ROOT/provenance/run_status_${STAMP}.txt"
LOG="$TARGET_ROOT/logs/edi_q95_recalibration_${STAMP}.log"

python -m src.cli.stage_edi_recalibration \
    --source-root "$SOURCE_ROOT" \
    --calibration-root "$CALIBRATION_ROOT" \
    --sanity-root "$SANITY_ROOT" \
    --config "$CONFIG"
mkdir -p "$TARGET_ROOT/provenance" "$TARGET_ROOT/logs"
started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
finalize() {
    status=$?
    ended="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'status=%s\nstarted_utc=%s\nended_utc=%s\nsource_root=%s\ncalibration_root=%s\nsanity_root=%s\ntarget_root=%s\nconfig=%s\n' \
        "$status" "$started" "$ended" "$SOURCE_ROOT" "$CALIBRATION_ROOT" \
        "$SANITY_ROOT" "$TARGET_ROOT" "$CONFIG" > "$STATUS"
    exit "$status"
}
trap finalize EXIT

run() {
    printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

run python -m src.cli.run_metrics --config "$CONFIG"
run python -m src.cli.refresh_edi_derived --config "$CONFIG"
run python -m src.cli.run_stats --config "$CONFIG" --metric edi

readarray -t FLAGS < <(python - "$CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
pipeline = cfg.get("pipeline", {}) or {}
print("true" if bool(pipeline.get("run_monitor", True)) else "false")
PY
)
if [[ "${FLAGS[0]}" == true ]]; then
    run python -m src.monitor.edi_monitor --experiment-config "$CONFIG"
fi

run python -m src.cli.audit_revision_outputs --config "$CONFIG"
run python -m scripts.audit_edi_q95_recalibration \
    --source-root "$SOURCE_ROOT" \
    --target-root "$TARGET_ROOT" \
    --config "$CONFIG"

MANIFEST="$TARGET_ROOT/provenance/frozen_edi_q95_${STAMP}.sha256"
(
    cd "$TARGET_ROOT"
    find results/tables provenance -type f \
        ! -name 'frozen_edi_q95_*.sha256' \
        ! -name 'run_status_*.txt' \
        -print0 | sort -z | xargs -0 sha256sum
) > "$MANIFEST"
(
    cd "$TARGET_ROOT"
    sha256sum -c "provenance/$(basename "$MANIFEST")" >/dev/null
)
printf 'Frozen derived EDI root: %s\n' "$TARGET_ROOT" | tee -a "$LOG"
