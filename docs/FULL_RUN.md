# Run the benchmark from source data

Use these steps to train the classifiers and calculate new results. To check the saved results without training, follow the [README](../README.md) instead.

The commands below cover the main benchmark, the Random Forest (RF) comparison, the neural network experiment and the flag thresholds. Three additional analyses start from saved results: the matched-flow Population Stability Index (PSI), the comparison of explanations on a common probability scale and the 100-draw resampling analysis. The repository includes their analysis routines and aggregate results, but not an automated workflow from raw traffic for these three analyses.

## 1. Prepare the environment

Use a fresh checkout on Linux. Run all commands from the repository root.

- Install Bash 4 or later, GNU core utilities, GNU time at `/usr/bin/time`, `curl` and `flock`.
- Use Python 3.13.9 to match the training environment. The version list below is for Linux.
- The tree and linear models use one CPU thread. Training the multilayer perceptron (MLP) requires a CUDA-compatible NVIDIA GPU and driver.
- Allow several days for a full run. Keep enough space for the exported traffic, data splits, fitted models and per-flow explanations.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements-linux.txt
python -m pytest -q tests
```

## 2. Obtain the traffic data

Download the HDF5 files from the [CESNET records](../README.md#train-the-models-from-source-data). Put them in the following directories:

```text
data/raw/cesnet/S/CESNET-TLS-Year22-S.h5
data/raw/cesnet/S/CESNET-QUICEXT-25-S.h5
data/raw/cesnet/XS/CESNET-QUIC22-XS.h5
```

If the files are elsewhere, set `CESNET_SOURCE_ROOT` to the directory that contains `S/` and `XS/`. The export step needs internet access to download the service maps.

## 3. Run the stages in order

Wait for each command to finish successfully before starting the next one.

```bash
bash scripts/run_experiments.sh export
bash scripts/run_experiments.sh train
bash scripts/run_experiments.sh calibrate
bash scripts/run_experiments.sh monitor
```

1. **Export** prepares the traffic data. Compare the fields, periods, row counts and service map checksums in the export manifests with `evidence/datasets/`. The fixed application lists are in `configs/datasets/label_policies/`.
2. **Train** fits the models, calculates explanations and runs the randomization checks. It includes the RF and MLP experiments. The Explanation Drift Index (EDI) scores in `revision_runs/v2/` are intermediate values.
3. **Calibrate** recomputes EDI using the 95th percentile of Wasserstein distances in the S1 calibration period. The RF comparison uses the main TLS scale. Integrated Gradients uses a separate scale. Each dataset needs an empty output directory under `revision_runs/v3/`. The script stops if its reference differs from the configured value by more than `1e-12`.
4. **Monitor** checks how the number of available flows affects the flags. It verifies the thresholds, flag counts and agreement with the full sample. The output directory `revision_runs/v3/monitor_budget_sensitivity/` must be new or empty.

Keep the training directories in place. The calibrated runs link to the original splits and explanations. Use a fresh checkout for a new run if the source code or settings have changed.

## 4. Compare the results

For each dataset, compare the files in `revision_runs/v3/*_ediq95/results/tables/` with the matching files in `evidence/core/`. Match records by run, method, sample and application as appropriate. Compare numerical values rather than file hashes across platforms.

The offline rebuild always reads `evidence/`. It does not automatically switch to newly trained models. The [table and figure guide](EVIDENCE.md) lists the inputs for each result.

## Optional: check the effect of training flows

These commands use the calibrated runs, including their saved splits and per-flow explanations. The first extracts the TLS application example in Figure 5. The loop recalculates S2 drift after removing flows used to fit the classifier from the reference sample.

```bash
mkdir -p build/extraction
python scripts/extract_sensitivity.py revision_runs/v3 --example > build/extraction/example.csv
for dataset in tls_year22 quicext25 quic22; do
  python scripts/extract_sensitivity.py revision_runs/v3 --dataset "$dataset" > "build/extraction/$dataset.csv"
done
```

The script checks all four SHAP components and EDI against the calibrated scores before excluding flows. It does not change the model, preprocessing or SHAP background. If no correctly classified reference flows remain, the new score is missing.

The optional `--psi` argument requires a matched-flow PSI checkpoint directory with one subdirectory per run. The script checks the file hashes, class, flow counts and EDI before reading the feature-group means. Without these checkpoints it omits the two PSI columns. The saved tables in `evidence/sensitivity/` already include these columns. The commands above do not generate the PSI checkpoints.
