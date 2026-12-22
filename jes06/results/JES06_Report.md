# JES06 — Shandong external cohort qualification

## Decision

The supplied primary-use archive is promising for a deeper endpoint validation. It is not yet a completed cross-fleet decision validation. The original five-fleet features, exact feature-extraction code and model/split pipeline are absent; the ten intended directions cannot be executed faithfully. No substitute comparisons or inferred feasibility classes are reported.

## C. Diagnostic capacity audit

- 86 uniquely identified cells, 16 protocols, 49,181 recorded cycles, 400,100 step-segment summaries. The processing log reports 87,484,642 original observations and 3,794,000 retained charging observations.
- The dataset release is the Shandong NMC532/graphite, nominal 2.4 Ah primary-use campaign (Wang, Gao and Tian, 2025, https://doi.org/10.5281/zenodo.14859405). Diagnostics every four operating cycles are confirmed by step 15 at recorded cycles 1, 6, 11, etc. Original filenames 61 and 62 are missing, consistent with the release; internal IDs 61 and 62 are different and are present.
- Rule selected after inspecting step structure but before model training: step 15, cycle modulo 5 equal to 1, mean discharge current −0.50 to −0.46 A, start ≥4.10 V, terminal 2.95–3.05 V, positive capacity and duration >60 s. 9,904/9,907 pass. Retain rejected rows for traceability: internal battery 45 cycle 936 (start 4.098359 V, capacity 1.881938 Ah; borderline), 51 cycle 211 (3.404719 V, 0.079200 Ah), 11 cycle 456 (3.457885 V, 0.093748 Ah). The latter two are evidently incomplete diagnostic discharges, not credible degradation jumps. Including the borderline record does not alter eligibility counts.
- Independent approximate coulomb check, mean current × duration /3600, against end discharge capacity: median relative discrepancy 0.0506%, maximum 3.47% among valid rows. This is an approximation using segment mean current, not raw numerical integration.
- First valid diagnostic capacity: mean 2.436634 Ah, SD 0.008128 Ah, range 2.418228–2.461647 Ah. Last observed relative SOH: 77.11–79.31%, mean 78.46%. Nine adjacent qualified diagnostic pairs increase by >1 percentage point; do not impose monotonicity or silently delete these samples.
- Divide by first valid diagnostic capacity; interpolate between qualified diagnostics only and apply a five-recorded-cycle centered rolling median (shortened at boundaries). No extrapolation. All but one cell have maximum qualified diagnostic gap of 5 cycles; one has gap 10. Labels are retrospective, not online features.

## D. Endpoint eligibility

| SOH | Eligible (first smoothed crossing at ≥40) | Early | Right-censored | Eligible fraction | Direct diagnostic first crossing ≥40 | Two successive diagnostic crossings, first ≥40 |
|---|---:|---:|---:|---:|---:|---:|
|90%|80|6|0|93.02%|85|85|
|85%|86|0|0|100%|86|86|
|80%|86|0|0|100%|86|80|

Early crossing at 90%: internal IDs 39, 40, 42, 43, 44 (protocol 6) and 69 (protocol 13). This concentration makes protocol-aware uncertainty important. Under nominal 2.4 Ah normalization only 65 reach 80%; the other 21 are right-censored. Initial-three diagnostic median normalization gives 85 eligible at 90%, 86 at 85%/80%. The 86/86 80% result is therefore conditional on the manuscript's initial-capacity normalization and single-crossing definition. The 90% classification is sensitive to diagnostic timing close to cycle 40; use interval-censored sensitivity rather than assuming exact interpolation timestamps.

## E. Feature compatibility

The 16-feature method (Wang et al., Nature Communications 2024, doi:10.1038/s41467-024-48779-z) uses voltage near charge cutoff and the constant-voltage current tail, plus cell-specific baseline changes and history in the V5 pipeline. Shandong has 4.2 V full charges. Audit rule: steps 12/22, at least four retained observations in 4.0–4.2 V reaching ≤4.02 V and ≥4.18 V; at least four retained observations with 0.1–0.5 A and V≥4.19 V reaching ≤0.12 A and ≥0.48 A; strictly increasing retained time after sorting. This is a window-support screen, not a proof of exact numerical feature recovery.

| Endpoint | Eligible pre-endpoint cycles (including initial cycles) | Both windows supported | Fully supported cells |
|---|---:|---:|---:|
|90%|31,098|30,994 (99.666%)|51/80|
|85%|40,724|40,542 (99.553%)|50/86|
|80%|47,546|47,297 (99.476%)|49/86|

All 86 cells support both windows in their first 10 cycles. 49,173 of 49,181 cycles contain retained main charging records. Across 49,173, 48,927 pass both windows and time check. Retained rows are ~9.0% of all logged positive-current observations (not necessarily identical to main-charge observations). Mean, std, skewness, kurtosis, slope, entropy, charge and duration from sparse samples may differ from dense-data values. The original feature code and raw charge observations are required for exact feature parity; missing eight charge cycles and time duplicates must be handled with a frozen causal policy. Do not fill skipped samples using future cycles. For an exact reproduction, run the original 16-feature extractor locally on the raw Shandong voltage/current traces and save per-cell per-cycle features; test compact extraction against a common raw subset with featurewise absolute/relative differences, not only coverage. If exact parity cannot be established, rerun all fleets with a common revised feature extraction pipeline and treat this as a new experiment.

## F. Ten directional transfer experiments — blocked, frozen design proposal

Shandong ↔ HUST, MIT, TJU-NCA, TJU-NCM, XJTU; 10 distinct directions, not statistically independent because fleets are reused. Before fitting, recover original five-fleet feature data, exact feature code, split seed logic, training and scoring scripts. Match 16 features plus baseline deltas and 20-cycle history; fit source 60%, source selection 20%, calibration 20%, target unlabelled/scored halves; cell-disjoint five splits, no target scoring labels in model selection. Preserve source selection and finite observed rank calibration. Match V5 threshold breakpoints, smoothed predictions, risk/waste definitions, 7% and 50% limits, common-margin and split-specific summaries. Save cell IDs, all scored prediction trajectories, source thresholds, D, classes and risk/waste curves. Repeat for 85% and 80% only where both fleets have eligible support; do not invent MIT/XJTU 80% results. Keep all negative cases. Compare 80% eligibility under diagnostic persistence as sensitivity.

## G. Statistical robustness (eligibility only; transfer uncertainty pending)

Observed cohort fractions, not population-generalization guarantees. Exact binomial descriptive intervals under independent common-probability assumption: 90% 85.43–97.40%, 85% and 80% 95.80–100%. A 10,000-draw bootstrap of the 16 protocol blocks (seed 20261221) gives 80.23–100% at 90%, degenerate 100–100% at 85%/80% because all observed cells cross; this cannot establish population certainty. 
A half-cohort split leaves 40 scored cells at 90% and 43 at 85%/80%. For a *pre-fixed* policy with zero misses and independent exchangeable test cells, one-sided exact 95% binomial upper bounds are 7.22% (40) and 6.73% (43). At 90% the half-cohort cannot independently establish ≤7% even with zero misses; at other endpoints this is possible only if zero misses and assumptions hold. The descriptive feasibility search itself is not an independent qualification test. Source calibration of 16 or 17 cells has best observed-order-statistic marginal miss bounds of 5.88% or 5.56%, respectively, not the nominal 5%. For F, report 1,000 cell-bootstrap resamples shared across splits plus protocol-block bootstrap sensitivity, maintain same support criteria and identify inconclusive cases; do not combine reused changes as independent trials.

## H. Manuscript

V6 working draft integrates the additional cohort's audit in an appendix and scope/limitations, cites the public dataset, and retains original V5 findings and abstract. It does not claim ten new completed transfers. This is not the final submission version; F and transfer-level G must precede finalization. No new source fleet or additional data collection is necessary at this moment; the required inputs are the previous reproducibility package and exact features.
