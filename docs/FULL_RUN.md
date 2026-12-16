# Running the experiments from source data

Use a fresh checkout on Linux with Bash 4 or later, GNU core utilities, GNU time at `/usr/bin/time`, curl and flock. The experiments used Python 3.13.9. The core tree and linear classifiers use one CPU thread. The multilayer perceptron (MLP) study uses CUDA for training and Integrated Gradients (IG) for explanations. A full run takes days and stores the exported flows, splits, fitted models and per-flow attribution arrays locally.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-linux.txt
```

The version list is specific to Linux and includes accelerator packages. The neural study also requires a compatible NVIDIA driver. To run the implementation tests in this environment, use `python -m pytest -q tests`.

Obtain the HDF5 variants listed below from the three dataset records in the [README](../README.md). Put them beneath `data/raw/cesnet/`, or point `CESNET_SOURCE_ROOT` at a directory with this layout:

```text
S/CESNET-TLS-Year22-S.h5
S/CESNET-QUICEXT-25-S.h5
XS/CESNET-QUIC22-XS.h5
```

Run in order **from the repository root**:

```bash
bash scripts/run_experiments.sh export
bash scripts/run_experiments.sh train
bash scripts/run_experiments.sh calibrate
bash scripts/run_experiments.sh monitor
```

1. **Export:** prepares the local data cache and retrieves service maps. Compare export counts, schemas, periods and service-map hashes with `evidence/datasets/`. The fixed-class policy is in `configs/datasets/label_policies/`.
2. **Train and explain:** trains and explains classifiers on three datasets and runs the Random Forest (RF) ablation, the neural study and the balanced TLS randomization check. The EDI values in `revision_runs/v2/` are intermediate results.
3. **Calibrate:** writes results to new, empty directories under `revision_runs/v3/*_ediq95/`. The reference is the 95th percentile of Wasserstein distances in the S1 primary baseline. The RF ablation uses the TLS core reference; IG uses a separate reference. If the measured reference differs from the published value by more than an absolute tolerance of `1e-12`, calibration stops before writing the new results.
4. **Monitor:** computes budget sensitivity from the calibrated results and saved attributions, then independently checks the thresholds, counts and decision agreement. This stage also requires a new, empty output directory.

The offline rebuild reads `evidence/`. To check a new run, compare its `results/tables/` with the corresponding `evidence/core/` tables by run ID, method, endpoint and class. Compare numerical values with floating-point tolerances; file hashes can differ across platforms.

These commands cover the core benchmark, the RF and IG studies, and the monitor. For the matched-flow PSI analysis, common-output pilot and 100-draw resampling study, the package provides analysis routines and aggregate data rather than a full pipeline from raw traffic. The [evidence map](EVIDENCE.md) identifies the starting data for each check.

## Recompute the additional sensitivity checks

The offline rebuild uses only aggregate records. To regenerate the feature example and the fitting-flow exclusions from calibrated runs that retain the split manifests, attributions and sample metadata, use:

```bash
mkdir -p build/extraction
python scripts/extract_sensitivity.py revision_runs/v3 --example > build/extraction/example.csv
for dataset in tls_year22 quicext25 quic22; do
  python scripts/extract_sensitivity.py revision_runs/v3 --dataset "$dataset" > "build/extraction/$dataset.csv"
done
```

Before excluding fitting flows, the extractor checks all four SHAP components and the composite against the calibrated scores. The exclusion changes the reference sample, not the fitted model, preprocessing or attribution background. A comparison with no remaining correct reference flows has a missing filtered score.

The optional `--psi` argument takes a matched-flow PSI checkpoint directory with a subdirectory per run. The extractor validates the checksums, class, counts and EDI before reading the two feature-group means. Without these checkpoints the two PSI columns are omitted. The distributed aggregates include those columns so that the support adjustment needs no flow-level data. The full-data commands above do not regenerate the matched-flow checkpoints.
