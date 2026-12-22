# A risk–waste feasibility method for transferring lithium-ion battery replacement thresholds across cell fleets

Research reproducibility archive for the JES manuscript (historical V5 and independent JES06–JES08 experiments; latest manuscript revision V12 uses a revised title). 

**Release status: recovered analysis repository, not an exact reproduction of V5/V12.** The original V5 training, domain adaptation and calibration-budget code, model checkpoints, exact cohort and split IDs, RWTH external data/predictions and the original bootstrap output have not been recovered. Manuscript-transcribed tables are distinct from computed outputs. Do not cite the historical findings as independently replayed. No code or files from the unrelated BES cell-monitoring project are included.

## Layout
- `historical_v5/`: 13 original manuscript tables in CSV and abstract, transcribed from V5. These are manuscript claims, not computed results.
- `jes06/`: Shandong diagnostic capacity, eligibility, robustness scripts, derived trajectories and output tables/figure.
- `jes07/`: compact charging-feature extraction, ridge transfers, source/target fitting controls, directional results, per-cell predictions, split lists, exact search check, report.
- `jes08/`: feature/split audits, alternative representations, source-only CNN and MMD/CORAL/DANN alignment, results and report. Architecture choices beyond V5 are independent reconstruction settings.
- `input_manifest.csv`: exact byte sizes/hashes of the input archives used; these are intentionally separate from Git history.
- `requirements.txt`, `verify_release.py`: environment and validation.

## Data
1. Original public HUST, MIT, TJU-NCA, TJU-NCM and XJTU per-cell feature/capacity CSV archive: Wang et al., 2024, [Zenodo record 11046967](https://doi.org/10.5281/zenodo.11046967), archive PINN4SOH-v1.zip. Place at `jes06/original_source/PINN4SOH-v1.zip`. Compare SHA-256 to input_manifest.csv; the exact used archive is also retained separately by the author.
2. Shandong primary-use compact data: Wang, Gao and Tian (2025), [Zenodo record 14859405](https://doi.org/10.5281/zenodo.14859405). Place the author-prepared `JES06_Shandong_Compact.zip` at `upload/JES06_Shandong_Compact.zip`. It is not the original dense source archive. The exact compact archive is retained separately by the author; compact preparation from the dense raw archive is not included.
3. Historical V5 manuscript is optional for `compare_v5_original_docx.py`; use `compare_v5.py` with the included table instead. The original manuscript is not distributed in this public-facing archive.
4. Inspected third-party preprocessing source: https://github.com/wang-fujin/Battery-dataset-preprocessing-code-library. Identifiers and hashes in `jes08/results/upstream_provenance.csv`; source files omitted; not needed for core reconstruction. If supplied, `audit_feature_ranges.py` refreshes their provenance.
5. RWTH historical external results are reported in V5 table 04 only. Exact raw data and experiment artifacts are missing.

Data usage and redistribution are subject to original source terms; review them before public posting. No new license assigned for this release, pending author's choice and third-party terms.

## Quick verification (no raw archives)
Use Python 3.12 and a virtual environment. Install the requirements, then run from the project root:
```bash
python -m pip install -r requirements.txt
python verify_release.py
python jes08/verify_results.py
python jes08/compare_v5.py
```
Verification checks archived result counts, finite scores, split audits, pilot duplicate detection and historical table counts; it does not rerun training or certify field performance.

## Full independent rerun
Use a fresh copy because scripts overwrite their result folders. Install PyTorch CPU 2.6.0 for the neural experiment (the prior run used 2.6.0+cpu). Run from the repository root on Linux with the archive inputs in the locations above:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python jes06/jes06_audit.py upload/JES06_Shandong_Compact.zip jes06/results
python jes06/robustness.py jes06/results
python jes07/extract_features.py upload/JES06_Shandong_Compact.zip jes07/shandong_proxy.csv.gz
python jes07/run_transfer.py . jes07/results
python jes07/check_exact.py . jes07/results
python jes07/target_control.py . jes07/results
python jes07/target_align.py . jes07/results
python jes07/build_report.py
python jes08/audit_cohort.py . jes08/results
python jes08/audit_feature_ranges.py . jes08/results
python jes08/audit_sampling.py . jes08/results
python jes08/audit_splits.py . jes08/results
python jes08/run_compat.py . jes08/results
python jes08/run_cnn.py . jes08/results
python jes08/run_cnn.py . jes08/results/full_alignment --full-align
python jes08/verify_results.py
python jes08/compare_v5.py
python jes08/build_results.py
```
The default neural pilot duplicates split 0 of full alignment; do not pool or count twice. The full alignment pickle is a trusted archived script output; never unpickle unknown files. Word manuscript builders are excluded as editorial artifacts; manuscript revisions are not required to replay the scientific scripts. Numerical results may differ across platform or package builds.

## Scientific interpretation and gaps
- Original V5: 16/20 common-margin infeasible and eight of ten external changes, historical only.
- Independent JES07: 260 ridge split fits over observed endpoint/feature combinations, with compact-feature limitations; 90% all16 ten of ten Shandong directions infeasible.
- Independent JES08: 1,500 ridge split evaluations and 300 unique neural directional split evaluations. Source-only CNN found 18/20 original directions infeasible, versus historical 16/20; feasibility agreement 18/20. These are not equivalent pipelines. The original adaptation-budget study is NOT reconstructed here.
- Endpoint eligibility is retrospective; 90% SOH is an illustrative preventive capacity endpoint, not physical failure. Risk of missed endpoints and wasted cycle life are defined in the reports. Cell/protocol bootstrap is descriptive, not prospective deployment qualification.
- No exact dense Shandong parity, independent real pack validation, or chemistry-causality claim. To call this the complete manuscript reproducibility package, recover or independently rerun the original missing experiments, update manuscript claims to match verified outcomes, and freeze the release and data licenses.

## Citation
Cite the manuscript after publication and the source data DOIs above. No repository DOI has been issued. 

## Core release storage note
This smaller archive omits only the 66.9 MB JES07 target_predictions.csv.gz. Retrieve it from the separately retained JES07_Reproducibility.zip (jes07/results/target_predictions.csv.gz), or regenerate it by running jes07/run_transfer.py. All scripts, split summaries, historical tables, derived features, neural events and other results remain included.
