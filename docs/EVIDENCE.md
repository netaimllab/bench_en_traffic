# Evidence map

Paths are relative to this repository. The word "pair" refers to two explanation endpoints, not necessarily to different times. S1 pairs have different seeds and sampled data; S2 pairs use train/test endpoints of the same fit; S3 pairs use separately fitted windows. All results are conditional on the study's fixed set of classes.

| Article item | Distributed inputs and reproduction |
| --- | --- |
| Tables 1-2: datasets and temporal design | The export manifests in `evidence/datasets/` list 57, 53 and 49 fields for TLS-Year22, QUICEXT-25 and QUIC22. Table 1 counts the features used by the classifiers: 53, 43 and 43, respectively, as listed in `feature_policy.include` in `configs/datasets/`. The temporal split catalog defines the periods; the core experiment configurations select the 21 combinations in Table 2. |
| Table 3: coverage and global PI | `evidence/core/*/results/tables/stability_metrics.csv` and `evidence/coverage/class_pair_population_coverage.csv`. The ledger has one row per expected class comparison, including missing rows. |
| Tables 4-6, Figures 4-5: performance and explanation drift | Core predictive, stability and normalization tables. `scripts/build_tables.py` distinguishes class-pooled means, configuration-weighted means and endpoint-pair-averaged contrasts; `scripts/rebuild.py` draws the figures. |
| Table 7: controlled RF ablation | `evidence/core/rf_ablation_tls_ediq95/`: 75 auxiliary fits, stability rows and contrasts. Rebuilt file: `build/tables/rf_ablation_contrasts.csv`. |
| Table 8: common-output pilot | `evidence/common_output/`: per-class approximation and temporal comparisons, per-seed/budget rank scores and engineering criteria. `build/tables/common_output_pilot.csv` reports the 4-versus-16-cycle agreement counts and resolution checks. This small pilot did not establish comparable model rankings. |
| Table 9: neural-network study | `evidence/core/mlp_ig_tls_ig256_ediq95/`: 24 auxiliary fits and class-level Integrated Gradients stability. The numerical error checks use `ig_role_diagnostics.csv`: 24 test endpoints and 9 S2 training endpoints. Rebuilt file: `build/tables/mlp_ig_protocol.csv`. |
| Tree-importance diagnostics | Each core dataset includes `ensemble_diagnostics.csv`, with one row per tree-model fit. The verifier averages each diagnostic within dataset, protocol and model before comparing ranges. `n_trees_total` counts all trees; `n_trees_with_splits` counts those with positive total importance. |
| Table 10, Figure 7: threshold exceedances | `evidence/monitor/monitor_percentile_summary.csv` records counts at five calibration percentiles. The verifier recomputes these counts from core EDI rows. Baseline rates use held-out S1 comparisons, not the S1 comparisons used for calibration. A flag is not a confirmed incident. |
| Table 11: monitor budgets | `evidence/monitor/results/tables/`. Agreement is temporal-only; effective support pools all protocols. Lower budgets subsample correctly classified flows, not raw traffic. |
| Figure 6: category-level PSI versus EDI | `evidence/matched_psi/strata.json.gz` contains run-level correlations; `summary.json.gz` is the resulting dataset summary. The verifier reaggregates correlation medians from strata; the renderer uses the verified summary. Retain undefined results as missing, not zero. |
| Sampling analyses in the text | `evidence/coverage/` records class retention and cohort overlap. `analysis/sampling/support.py` rebuilds fixed/available support contrasts. `evidence/sampling/` also contains the 100-draw resampling contrasts and summaries. |
| Figures 1-3 | The hypothetical feature ranking and two workflow schematics are generated from the sources in `figures/`; they are not observations. |

## What the files represent

- `predictive_metrics.csv`: one classifier run per row. `stability_metrics.csv`: local attribution rows are class-specific; global PI rows are not.
- `edi` is the four-component native-output Explanation Drift Index. `edi_pi` is the rank-only composite. Output scales and reference populations differ across model families; the lower score is not evidence of a universally more stable model.
- Of 12,600 possible SHAP class comparisons, 765 lack at least one correctly classified endpoint. Missing comparisons are not zero drift. Predictive macro-F1 and SHAP do not necessarily use the same test flows.
- The PI controls use a separately drawn sample and three permutations per feature (two in the core QUIC evaluations). If no usable original ranking is available, it is recomputed on the control sample. The shuffled-label refit uses at most 100,000 training flows, versus 200,000 for the core fit. These comparisons do not isolate label shuffling. The identity comparison is one by definition.
- Matched-flow PSI uses distinct training-decile boundaries and open tails. With fewer than three distinct boundaries, it uses midpoints between consecutive distinct training values or, for a constant value `c`, a central interval of half-width `max(abs(c) * 1e-9, 1e-9)`. Bin proportions below `1e-8` are set to `1e-8`.
- The packet-size/volume category combines packet-size bins, byte counts, packet counts and packet-sequence length. Timing is a separate category. The offline verifier summarizes saved correlations; it does not extract features or run classifiers.
- The derived tables retain the numerical values, but omit local paths to split and explanation manifests. `SHA256SUMS` lists the checksums of the distributed files.
- Use `scripts/rebuild.py --diagrams` to generate the seven numbered article figures.
