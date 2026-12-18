# Temporal Stability of Classifier Explanations for Encrypted Traffic: A TLS and QUIC Benchmark

Reproducibility materials for **Temporal Stability of Classifier Explanations for Encrypted Traffic: A TLS and QUIC Benchmark**, by N. Marline Joys Kumari, Lalfakzuala, and Lalhruaizela Chhangte.

The benchmark compares explanations across seeds within a period (S1), across periods for a frozen classifier (S2), and across separately trained rolling windows (S3). It covers 252 core classifier runs across 204 training designs on three CESNET datasets. The 96 frozen evaluations share 48 training designs: different test periods can use the same training and validation schedule, classifier family and seed. The Random Forest ablation and neural-network study are separate. This repository contains code, experiment configurations and derived numerical data; it does not redistribute network traffic.

## Verify the results with the Python standard library

From this directory, using Python 3.10 or later:

```bash
python3 scripts/verify.py
```

The verifier checks SHA-256 hashes and reconstructs the Explanation Drift Index (EDI) from its saved components. It checks the frozen-versus-retrained contrasts, the monitor counts at all five calibration percentiles, and the number of evaluable class comparisons. It reproduces the Population Stability Index (PSI) correlation summaries from run-level correlations. It also checks the per-tree diagnostic ranges and the Integrated Gradients errors at both test and training endpoints. It requires neither network access nor model training.

| Dataset | Classifier runs | Evaluable SHAP class comparisons | Global PI comparisons | S3 minus S2 EDI |
| --- | ---: | ---: | ---: | ---: |
| TLS-Year22 | 108 | 5,268 | 72 | +0.07585 |
| QUICEXT-25 | 96 | 4,253 | 60 | +0.09118 |
| QUIC22 | 48 | 2,314 | 24 | Not evaluated: no S3 |

Each comparison pair receives equal weight after averaging eligible applications within the pair. S2 compares training and test traffic from one fitted classifier. S3 minus S1 compares rolling refits with repeated fits within a period; the mean EDI differences are +0.06469 on TLS-Year22 and +0.05105 on QUICEXT-25. The contrasts describe the evaluated configurations rather than a causal effect of retraining. The 11,991 measurements are not independent trials. The SHapley Additive exPlanations (SHAP) analysis uses correctly classified flows within each class. For permutation importance (PI), the benchmark compares global feature rankings using top-10 overlap and Spearman rank correlation.

## Rebuild publication tables and figures

```bash
python3 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r environment/requirements-analysis.txt
python scripts/rebuild.py
```

The script writes tables, support-sensitivity results, and Figures 1 and 4 through 8 to `build/`. To compile Figures 2 and 3 as well, install `pdflatex` with TikZ, standalone and newtx, then run `python scripts/rebuild.py --diagrams`. Figure 1 illustrates a hypothetical example. Figure 4 compares macro-F1 for frozen and retrained classifiers tested in the same month, matched by model family and seed. The test flows need not be identical. Figure 5 shows the observed ranks of flow features for one TLS application in two test months. Figure 6 compares distance normalizations and rank-only drift. Figure 7 contrasts correct-flow estimates with three fixed-bin sampling schemes. Figure 8 separates held-out S1, S2 and S3 flag rates. The rebuild also checks training designs and computes the effects of calibration period, flow counts, training-sample overlap and omitted model families, seeds or windows.

The script writes CSV tables and LaTeX fragments to `build/tables/`. These include protocol means, comparisons at equal elapsed times, flag rates by model family and flow count, and ranking agreement across budgets and seeds. Numerical results should agree at the reported precision; PDF encoding can vary with the rendering software. The [evidence map](docs/EVIDENCE.md) lists the inputs and aggregation method for each table and figure.

## Refit the models

The [full experiment instructions](docs/FULL_RUN.md) describe the Linux environment, source data and hardware needed to train the models. They also explain how to apply the baseline 95th-percentile calibration used in the article. Training is optional if you only need to verify the distributed results.

## Data access and reuse

The source datasets are [CESNET-TLS-Year22](https://doi.org/10.5281/zenodo.10608607), [CESNET-QUICEXT-25](https://doi.org/10.5281/zenodo.17249078), and [CESNET-QUIC22](https://doi.org/10.5281/zenodo.7963302). Obtain them directly from their providers under the applicable terms. This package excludes raw flows, flow-level identifiers, fitted model binaries, and per-flow attribution arrays.
