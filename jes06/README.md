# JES06 — reproducibility instructions

Input: JES06_Shandong_Compact.zip, unchanged supplied data. Python 3 with pandas, numpy, scipy and matplotlib.

Run from the extracted package directory:
```bash
python jes06_audit.py /path/to/JES06_Shandong_Compact.zip results
python robustness.py results
```

Main outputs: diagnostic_discharge_audit.csv (all diagnostic candidates and flags), cell_eligibility.csv (86 cells, endpoint cycles and status), soh_trajectories.csv.gz (bracketed reconstructed trajectories), charging_window_audit.csv.gz (retained charge-window support, not exact raw features), endpoint_window_support.csv (includes missing cycles and excludes ineligible cells), protocol_summary.csv, endpoint_summary.csv, capacity_sensitivity_cells.csv, capacity_sensitivity_summary.csv, protocol_bootstrap.csv, diagnostic_capacity_crosscheck.csv, shandong_soh.png. Cycle indices are the supplied recorded cycles, inclusive of diagnostic cycles. No original cross-fleet training was run.

Data attribution: Wang S, Gao F, Tian H. Data for: Deep sorting of reused batteries for enabling long-term consistency grouping with unknown prior conditions. Zenodo (2025), https://doi.org/10.5281/zenodo.14859405. The compact archive is not included. All 86 internal battery identifiers are retained; original filename numbers 61 and 62 are absent, not the internal IDs 61 and 62.
