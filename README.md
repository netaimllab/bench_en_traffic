# Temporal Stability of Classifier Explanations for Encrypted Traffic: A TLS and QUIC Benchmark

N. Marline Joys Kumari, Lalfakzuala, and Lalhruaizela Chhangte

This benchmark measures how feature importance changes over time when classifiers identify applications in encrypted traffic. It uses encrypted traffic from three CESNET datasets. The repository includes the code, experiment settings and derived results. You can check the results and rebuild the figures without downloading traffic or training models.

## Check the results

Run the commands below from the repository root. The first check needs only Python 3.10 or later and works offline.

```bash
python3 scripts/verify.py
```

The script checks the files against `SHA256SUMS` and recalculates the Explanation Drift Index (EDI) from the saved components. It also checks application coverage, differences between protocols, flag counts at five thresholds, feature drift correlations, tree statistics and Integrated Gradients errors. A successful check ends with `PASS`.

## Rebuild the tables and figures

Use a separate Python environment. On Linux or macOS, run:

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r environment/requirements-analysis.txt
python scripts/rebuild.py
```

The script verifies the inputs, then writes CSV tables and LaTeX table fragments to `build/tables/`, flow-count comparisons to `build/support/`, and Figures 1 and 4 to 8 to `build/figures/`. Figure 1 is an illustration, not an experimental result.

To include the two diagrams (Figures 2 and 3), install `pdflatex` with TikZ, `standalone` and `newtx`, then run:

```bash
python scripts/rebuild.py --diagrams
```

The [table and figure guide](docs/EVIDENCE.md) lists the inputs and calculations for each result. The article plots used Matplotlib 3.9.3. Other versions can change the spacing and page size. Compare the numerical values rather than the PDF files.

## Interpret the results

- **S1, within one period:** compare fits with different seeds. The sampled flows can also differ.
- **S2, frozen classifier:** compare training and test traffic from different periods using the same fitted classifier.
- **S3, rolling retraining:** compare test traffic from different periods using a separate fit for each training window.

The main analysis uses SHapley Additive exPlanations (SHAP) for correctly classified flows within each application. Higher EDI means greater change. Permutation importance (PI) compares global feature rankings using top-ten overlap and Spearman correlation.

| Dataset | Classifier runs | SHAP application comparisons | Global PI comparisons | Mean SHAP EDI: S3 minus S1 | Mean SHAP EDI: S3 minus S2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLS-Year22 | 108 | 5,268 | 72 | +0.06469 | +0.07585 |
| QUICEXT-25 | 96 | 4,253 | 60 | +0.05105 | +0.09118 |
| QUIC22 | 48 | 2,314 | 24 | No S3 | No S3 |

Each SHAP comparison pair has equal weight after averaging over eligible applications. Of 12,600 possible comparisons, 765 lack a correct prediction in one or both samples. They are missing, not zero drift. The differences between protocols do not isolate the effect of retraining.

The 252 runs use 204 distinct training designs. The 96 S2 runs reuse 48 combinations of training and validation periods, model family and seed. The 11,991 SHAP and PI measurements are not independent trials. The additional Random Forest training variants and the neural network study are not included in these totals.

## Train the models from source data

The [experiment guide](docs/FULL_RUN.md) describes the Linux environment, required files, training steps and calibration. It also lists the analyses that start from saved results rather than raw traffic.

Obtain [CESNET-TLS-Year22](https://doi.org/10.5281/zenodo.10608607), [CESNET-QUICEXT-25](https://doi.org/10.5281/zenodo.17249078) and [CESNET-QUIC22](https://doi.org/10.5281/zenodo.7963302) from the providers under their terms. This repository does not include raw flows, flow identifiers, fitted models or per-flow attributions.
