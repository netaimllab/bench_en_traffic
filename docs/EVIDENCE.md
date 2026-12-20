# Guide to the tables and figures

Run `python scripts/rebuild.py --diagrams` from the repository root to rebuild all eight figures and the numerical results. The [README](../README.md) describes the software requirements and the option to skip the two diagrams.

The rebuild reads `evidence/`. Unless noted otherwise, the filenames below refer to outputs in `build/tables/`. The figures are in `build/figures/`. The script writes seven LaTeX table fragments. For other numerical tables, compare the article with the CSV summaries or the inputs listed below.

## How to read the measurements

- **S1:** compare fits with different seeds and sampled flows within the same period.
- **S2:** compare explanations on training and test traffic using one fitted classifier.
- **S3:** compare explanations on test traffic from two separately fitted rolling windows. QUIC22 has no S3.
- **Coverage:** each application comparison needs at least one correctly classified flow in both samples. Of 12,600 possible SHAP comparisons, 765 do not meet this requirement. Missing comparisons do not count as zero drift. The samples for macro-F1 and SHAP can differ.
- **Drift:** `edi` combines top-ten overlap, Spearman correlation, sign stability and Wasserstein distance. For permutation importance (PI), `edi_pi` uses only the first two components. Higher scores mean greater change. Models can differ in their output scales and in the applications they classify correctly.
- **Averaging:** for the main SHAP results, average eligible applications within a comparison pair, then give each pair equal weight. Files ending in `_class_pooled.csv` instead give each application row equal weight. Do not use those files for the main protocol means.

## Tables

| Table | How to check the result |
| --- | --- |
| 1. Related work | This table compares the cited studies. It does not use benchmark data. |
| 2. Datasets | The manifests in `evidence/datasets/` list 57, 53 and 49 exported fields for TLS-Year22, QUICEXT-25 and QUIC22. The classifiers use 53, 43 and 43 features, respectively. See `feature_policy.include` in `configs/datasets/`. |
| 3. Calendar | The experiment settings select 21 configurations from `configs/experiments/temporal_splits.yaml`. For S2, `training_designs.csv` counts distinct combinations of training and validation periods, model family and seed within each dataset. |
| 4. Coverage and PI | `core_coverage.tex` uses `evidence/coverage/class_pair_population_coverage.csv` and the dataset tables in `evidence/core/`. The coverage file includes missing comparisons. The 156 global PI comparisons cover S1 and S3 only. |
| 5. Within-period performance | `predictive_s1.csv` reports means and sample standard deviations across S1 periods and seeds for each model. |
| 6. Protocol means | `protocol_means.csv` gives macro-F1, SHAP drift and the mean number of shared top-ten features. Average macro-F1 across runs of each model, then across models. |
| 7. Frozen classifiers | Use the S2 rows with `floor=0` in `periods_and_contrasts.csv`. These include all evaluable comparisons. For S2, only the test period has a macro-F1 value. For S3, both values refer to test periods. |
| 8. Flow counts | `support_contrasts.tex` uses `evidence/sampling/contrasts.csv`. A model and application qualify only if every S2 and S3 sample meets the minimum. Each qualifying combination contributes nine pairs per protocol. Models receive equal weight. The last two rows summarize 100 draws from the group with at least ten correct predictions per sample. |
| 9. Neural classifier | `mlp_ig_protocol.csv` summarizes 24 fits and 1,195 application comparisons using Integrated Gradients (IG). The inputs are in `evidence/core/mlp_ig_tls_ig256_ediq95/`. |
| 10. Model comparisons | `shap_model_configuration.csv` uses each model's own output scale. Average applications within run pairs and run pairs within configuration pairs. Give each configuration pair equal weight. |
| 11. Random Forest settings | `rf_ablation_contrasts.csv` compares 75 fits in `evidence/core/rf_ablation_tls_ediq95/`. Match EDI by application, configuration and seed pair. Match macro-F1 by configuration and seed. The analysis is descriptive and does not use the interval columns. |
| 12. Common probability scale | `common_output_pilot.csv` compares rankings from `evidence/common_output/`. The `agree` count compares 4 and 16 cycles at the same seed. The `seed_agree_16` count compares seeds at 16 cycles. Both require at least nine shared top-ten features. Each check uses 24 comparisons per model. |
| 13. Flag rates | `flags_by_protocol.csv` separates held-out S1, S2 and S3. The combined S2 and S3 counts match the temporal totals in `evidence/monitor/monitor_percentile_summary.csv`. |
| 14. Reduced samples | `temporal_budgets.csv` covers S2 and S3, or S2 alone for QUIC22. It compares full-sample flags with flags from smaller samples using fixed or recalibrated thresholds. Cohen's kappa uses the recalibrated flags pooled over three subsampling seeds. `monitor_budget_support.csv` covers all protocols. |
| 15. Calibration | `calibration.tex` reports the TLS results. `calibration.csv` varies the S1 period used to set the distance scale, the flag threshold or both. S1 flag rates exclude the calibration period. Protocol EDI means include all pairs. Rank-only thresholds are fitted separately. |

## Figures

| Figure | How to check the result |
| --- | --- |
| 1 to 3. Illustration and diagrams | The sources in `figures/` draw a hypothetical feature ranking and two diagrams. They do not report observed scores. |
| 4. Shared test months | `shared_test_months.csv` matches S3 and S2 by test month, model family and seed, not by individual flow. Each vertical tick shows the mean macro-F1 difference across three seeds. The capped line spans the minimum and maximum. |
| 5. Application example | `evidence/sensitivity/example.csv` gives mean absolute Random Forest SHAP values for all 53 features of the TLS application `appnexus` (label 0). Rank the features separately for each month and seed. `application_ranks.csv` includes features that appear in any of the six top-ten lists. `application_comparisons.csv` also gives the S1 overlap, EDI, macro-F1 and flags. |
| 6. Distance scale and components | `normalization_contrasts.csv` gives S3 minus S2 for each model and dataset with S3. The model-specific scale uses each model's 95th percentile in the S1 calibration period. Rank-only drift excludes sign and distance. |
| 7. Feature and explanation drift | `psi_correlations.csv` summarizes the correlations in `evidence/matched_psi/strata.json.gz`. Panel (a) varies the minimum number of correct predictions. Panel (b) keeps the applications and training bins fixed and varies the flows used to estimate the Population Stability Index (PSI). |
| 8. Flag rates | The threshold is a percentile of S1 calibration EDI for each model and dataset. A flag requires EDI strictly above that threshold. `flags_by_protocol.csv` gives the counts and rates at all five percentiles. |

## Additional checks

### Temporal comparisons

- In `periods_and_contrasts.csv`, positive values of `floor` set the minimum correct-flow count for every sample in the selected protocols. The files ending in `_application_pairs.csv` give individual application comparisons. For the two annual datasets, `_periods_by_fit.csv` and `_matched_frozen.csv` give results by fit and comparisons shared by the medium and long intervals.
- `equal_gap_contrasts.csv` compares S3 and S2 at the same elapsed time. Count from training to testing for S2 and between test months for S3. Both two-month TLS window pairs contribute to the S3 mean. Average the differences across the four model families. Equal gaps do not imply identical dates or flows.
- `omitted_designs.csv` removes one model family, seed or S3 window at a time, along with the affected pairs. The distance scale stays fixed. Each of the 20 omissions has two comparisons, against S1 and S2.
- `flag_rates_by_support.csv` separates S2 flag rates by family and by whether the smaller of the two correct-flow counts is below ten. It uses the 80th percentile.

### Flow selection and feature drift

- `evidence/coverage/` records application coverage and sample overlap. The rebuild checks the results of `analysis/sampling/support.py` against `evidence/sampling/`. It also checks the 100-draw summaries against the individual draws.
- `sensitivity.csv` compares S2 scores before and after excluding flows used to fit the classifier. Both means use the applications that remain eligible. For `support_adjustment.csv`, the analysis removes the linear effects of the two ranked flow counts from the ranks of PSI and EDI, then correlates the residuals.
- For Figure 7, take the median over the three seeds, then the median over model and configuration combinations. A combination needs all three seed correlations. Leave undefined values missing. The verifier checks the medians against `evidence/matched_psi/summary.json.gz`; it does not recompute PSI from raw flows.
- In the fixed-bin comparison, **broad** uses up to 5,000 flows per application regardless of prediction. **Correct** uses correctly classified explanation flows. **Matched** samples from the broad group to match the correct-flow count in each period, not the identities of the flows.
- The ten-bin PSI calculation uses distinct training deciles and open outer bins. If fewer than three boundaries remain, use midpoints between distinct training values. For a constant value `c`, use a central interval with half-width `max(abs(c) * 1e-9, 1e-9)`. Set proportions below `1e-8` to `1e-8`.
- The size and volume group includes packet-size bins, byte and packet counts, and packet-sequence length. The timing group (`timing_interarrival`) includes inter-packet-time bins, flow and packet-sequence durations, and the number of round trips, not round-trip time.

### Classifier and explanation checks

- The randomization checks cover 76 runs: 36 on TLS-Year22 with all three seeds, 24 on QUICEXT-25 and 16 on QUIC22 with seeds 42 and 456. Each model uses the S1 calibration period, the longest S2 interval and the first S3 window where available.
- Both controls use the same sample of up to 100 flows per application. It is drawn separately from the same capped test pool as the original PI sample, so the samples can overlap. The controls use three permutations per feature. The main analysis uses three for TLS and two for QUIC. The code recomputes a missing original ranking on the control sample. The shuffled-label refit uses at most 100,000 training flows, compared with 200,000 for the original fit. This comparison does not isolate label shuffling. Comparing a ranking with itself gives one by definition for overlap and rank correlation.
- Each main dataset's `ensemble_diagnostics.csv` has one row per tree-based fit. The verifier averages each statistic by dataset, protocol and model before checking its range. `n_trees_total` counts all trees. `n_trees_with_splits` counts those with positive total importance.
- `pilot_errors.csv` gives the maximum errors from the 36 runs in `evidence/sensitivity/pilot_residuals.json`. Small errors in the predicted probabilities do not establish agreement between feature rankings.
