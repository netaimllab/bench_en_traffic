#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${1:?Usage: scripts/reproduce_revision_v2.sh <revision-config.yaml>}"
if [[ ! -f "$CONFIG" ]]; then
    echo "Experiment config not found: $CONFIG" >&2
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

OUTPUT_ROOT="$(python - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
pipeline = cfg.get("pipeline", {})
if any(pipeline.get(flag, False) for flag in ("run_tables", "run_plots", "run_report")):
    raise SystemExit("For article tables and figures use scripts/rebuild.py, not per-run reporting flags.")
print(Path(cfg['output_root']).resolve())
PY
)"
STATE_DIR="$OUTPUT_ROOT/.pipeline"
LOG_DIR="$OUTPUT_ROOT/logs"
PROVENANCE_DIR="$OUTPUT_ROOT/provenance"
mkdir -p "$STATE_DIR" "$LOG_DIR" "$PROVENANCE_DIR"
RESOURCE_CSV="$PROVENANCE_DIR/resource_usage.csv"
RESOURCE_SUMMARY="$PROVENANCE_DIR/resource_usage_summary.json"
RESOURCE_MONITOR_PID=""

mapfile -t CONFIG_DEPENDENCIES < <(python - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path

config = Path(sys.argv[1])
cfg = yaml.safe_load(config.read_text()) or {}
paths = {config}
for key in ("dataset_config", "temporal_protocol_path", "metrics_config"):
    value = cfg.get(key)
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
    printf '%s\n' scripts/reproduce_revision_v2.sh
    printf '%s\n' "${CONFIG_DEPENDENCIES[@]}"
} | sort -u | xargs sha256sum | sha256sum | cut -d' ' -f1)"
FINGERPRINT_PATH="$PROVENANCE_DIR/source_config_fingerprint.sha256"
if [[ -f "$FINGERPRINT_PATH" ]]; then
    PREVIOUS_FINGERPRINT="$(tr -d '[:space:]' < "$FINGERPRINT_PATH")"
    if [[ -n "$PREVIOUS_FINGERPRINT" && "$PREVIOUS_FINGERPRINT" != "$FINGERPRINT" ]]; then
        echo "Refusing to mix artifacts from different source/config fingerprints." >&2
        echo "Existing: $PREVIOUS_FINGERPRINT" >&2
        echo "Current:  $FINGERPRINT" >&2
        echo "Use a new output_root in the experiment config." >&2
        exit 3
    fi
fi
printf '%s\n' "$FINGERPRINT" > "$FINGERPRINT_PATH"

python -m src.cli.revision_preflight --config "$CONFIG"

python --version > "$PROVENANCE_DIR/python_version.txt" 2>&1
python -m pip freeze > "$PROVENANCE_DIR/pip_freeze.txt"
nvidia-smi -q > "$PROVENANCE_DIR/nvidia_smi.txt" 2>&1 || true

start_resource_monitor() {
    local interval="${REVISION_RESOURCE_INTERVAL_SECONDS:-15}"
    if [[ ! -s "$RESOURCE_CSV" ]]; then
        printf '%s\n' \
            'timestamp,memory_used_mib,memory_available_mib,swap_used_mib,gpu_memory_used_mib,gpu_utilization_pct' \
            > "$RESOURCE_CSV"
    fi
    (
        while true; do
            local timestamp memory_used memory_available swap_used
            local gpu_memory="" gpu_utilization="" gpu_line=""
            timestamp="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            if [[ -r /proc/meminfo ]]; then
                memory_used="$(awk '
                    /MemTotal:/ {total=$2}
                    /MemAvailable:/ {available=$2}
                    END {printf "%.3f", (total-available)/1024}
                ' /proc/meminfo)"
                memory_available="$(awk '
                    /MemAvailable:/ {printf "%.3f", $2/1024}
                ' /proc/meminfo)"
                swap_used="$(awk '
                    /SwapTotal:/ {total=$2}
                    /SwapFree:/ {free=$2}
                    END {printf "%.3f", (total-free)/1024}
                ' /proc/meminfo)"
            else
                memory_used=""
                memory_available=""
                swap_used=""
            fi
            gpu_line="$(nvidia-smi \
                --query-gpu=memory.used,utilization.gpu \
                --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
            if [[ -n "$gpu_line" ]]; then
                IFS=',' read -r gpu_memory gpu_utilization <<< "$gpu_line"
                gpu_memory="${gpu_memory//[[:space:]]/}"
                gpu_utilization="${gpu_utilization//[[:space:]]/}"
            fi
            printf '%s,%s,%s,%s,%s,%s\n' \
                "$timestamp" "$memory_used" "$memory_available" "$swap_used" \
                "$gpu_memory" "$gpu_utilization" >> "$RESOURCE_CSV"
            sleep "$interval"
        done
    ) &
    RESOURCE_MONITOR_PID="$!"
}

stop_resource_monitor() {
    if [[ -n "$RESOURCE_MONITOR_PID" ]]; then
        kill "$RESOURCE_MONITOR_PID" 2>/dev/null || true
        wait "$RESOURCE_MONITOR_PID" 2>/dev/null || true
        RESOURCE_MONITOR_PID=""
    fi
}

write_resource_summary() {
    if [[ -s "$RESOURCE_CSV" ]]; then
        python -m src.cli.resource_telemetry \
            --input "$RESOURCE_CSV" \
            --output "$RESOURCE_SUMMARY"
    fi
}

finalize_resource_monitor() {
    local status="$?"
    trap - EXIT
    set +e
    stop_resource_monitor
    write_resource_summary
    printf 'status=%s\nstarted_utc=%s\nended_utc=%s\nconfig=%s\nfingerprint=%s\n' \
        "$status" "$PIPELINE_STARTED_UTC" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$CONFIG" "$FINGERPRINT" > "$PIPELINE_STATUS_PATH"
    exit "$status"
}

PIPELINE_STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
PIPELINE_STATUS_PATH="$(mktemp "$PROVENANCE_DIR/run_status_pipeline_XXXXXXXX.txt")"
trap finalize_resource_monitor EXIT
start_resource_monitor

phase_enabled() {
    python - "$CONFIG" "$1" "$2" <<'PY'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
pipeline = cfg.get('pipeline', {}) or {}
default = sys.argv[3].lower() == 'true'
print('true' if bool(pipeline.get(sys.argv[2], default)) else 'false')
PY
}

run_phase() {
    local name="$1"
    shift
    local marker="$STATE_DIR/${name}.${FINGERPRINT}.done"
    local log="$LOG_DIR/${name}.log"
    if [[ -f "$marker" ]]; then
        echo "[$(date -Is)] SKIP $name (matching fingerprint already complete)"
        return 0
    fi
    echo "[$(date -Is)] START $name" | tee -a "$log"
    set +e
    "$@" 2>&1 | tee -a "$log"
    local status="${PIPESTATUS[0]}"
    set -e
    if [[ "$status" -ne 0 ]]; then
        echo "[$(date -Is)] FAIL $name (exit=$status)" | tee -a "$log" >&2
        return "$status"
    fi
    touch "$marker"
    echo "[$(date -Is)] DONE $name" | tee -a "$log"
}

run_phase make_splits python -m src.cli.make_splits --config "$CONFIG"
run_phase train python -m src.cli.run_train --config "$CONFIG"

if [[ "$(phase_enabled run_drift true)" == true ]]; then
    run_phase drift python -m src.cli.run_drift --config "$CONFIG"
fi
if [[ "$(phase_enabled run_explain true)" == true ]]; then
    run_phase explain python -m src.cli.run_explain --config "$CONFIG"
fi
if [[ "$(phase_enabled run_metrics true)" == true ]]; then
    run_phase metrics python -m src.cli.run_metrics --config "$CONFIG"
fi
if [[ "$(phase_enabled run_shap_budget_analysis false)" == true ]]; then
    run_phase shap_budget python -m src.cli.analyze_shap_budget --config "$CONFIG"
fi
if [[ "$(phase_enabled run_ensemble_diagnostics true)" == true ]]; then
    run_phase ensemble_diagnostics python -m src.cli.run_ensemble_diagnostics --config "$CONFIG"
fi
if [[ "$(phase_enabled run_rf_ablation_analysis false)" == true ]]; then
    run_phase rf_ablation_analysis python -m src.cli.analyze_rf_ablation --config "$CONFIG"
fi
if [[ "$(phase_enabled run_sanity true)" == true ]]; then
    run_phase sanity python -m src.cli.run_sanity --config "$CONFIG"
fi
if [[ "$(phase_enabled run_stats true)" == true ]]; then
    run_phase stats python -m src.cli.run_stats --config "$CONFIG" --metric edi
fi
if [[ "$(phase_enabled run_monitor true)" == true ]]; then
    run_phase monitor python -m src.monitor.edi_monitor --experiment-config "$CONFIG"
fi

stop_resource_monitor
write_resource_summary

run_phase methodology_audit python -m src.cli.audit_revision_outputs --config "$CONFIG"

run_phase final_output_audit python -m src.cli.audit_revision_outputs --config "$CONFIG"

echo "[$(date -Is)] REVISION RUN COMPLETE: $CONFIG"
