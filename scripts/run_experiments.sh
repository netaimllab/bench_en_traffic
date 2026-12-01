#!/usr/bin/env bash
# Linux full-data route. No stage is started unless expressly named.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NETXAI_MODEL_N_JOBS=1 NETXAI_PERM_N_JOBS=1
C=configs/experiments/revision_v2
case "${1:-}" in
  export) bash scripts/export_revision_v2_datasets.sh ;;
  train)
    for dataset in tls_year22 quicext25 quic22 rf_ablation_tls mlp_ig_tls_ig256; do
      bash scripts/reproduce_revision_v2.sh "$C/$dataset.yaml"
    done
    bash scripts/run_sanity_supplement.sh "$C/tls_year22_sanity_supplement.yaml"
    ;;
  calibrate)
    bash scripts/run_edi_q95_recalibration.sh revision_runs/v2/tls_year22 "$C/tls_year22_ediq95.yaml" revision_runs/v2/tls_year22 revision_runs/v2/tls_year22_sanity_supplement
    bash scripts/run_edi_q95_recalibration.sh revision_runs/v2/quicext25_r2 "$C/quicext25_ediq95.yaml"
    bash scripts/run_edi_q95_recalibration.sh revision_runs/v2/quic22 "$C/quic22_ediq95.yaml"
    bash scripts/run_edi_q95_recalibration.sh revision_runs/v2/rf_ablation_tls "$C/rf_ablation_tls_ediq95.yaml" revision_runs/v3/tls_year22_ediq95
    bash scripts/run_edi_q95_recalibration.sh revision_runs/v2/mlp_ig_tls_ig256 "$C/mlp_ig_tls_ig256_ediq95.yaml"
    ;;
  monitor)
    python -m src.cli.analyze_monitor_budget --config "$C/monitor_budget_sensitivity.yaml"
    python -m scripts.audit_monitor_budget --config "$C/monitor_budget_sensitivity.yaml" \
      --root revision_runs/v3/monitor_budget_sensitivity
    ;;
  *) echo 'Usage: bash scripts/run_experiments.sh {export|train|calibrate|monitor}' >&2; exit 2 ;;
esac
