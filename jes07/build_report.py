import pandas as pd,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('jes07/results');d=pd.read_csv(p/'directions.csv');s=pd.read_csv(p/'split_results.csv');c=pd.read_csv(p/'target_fit_control.csv');a=pd.read_csv(p/'diagonal_alignment.csv');e=pd.read_csv(p/'eligibility.csv')
x=d[(d.endpoint==90)&(d.variant=='all16')].copy(); x=x.merge(a[a.variant=='all16'][['source','target','D','bootstrap_feasible','median_target_rmse']],on=['source','target'],suffixes=('','_aligned')); x=x.merge(c[c.variant=='all16'][['source','target','D','bootstrap_feasible']],on=['source','target'],suffixes=('','_target')); x=x.merge(s[(s.endpoint==90)&(s.variant=='all16')].groupby(['source','target']).target_cell_rmse.median().reset_index(),on=['source','target'])
x.to_csv(p/'comparison90.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(10,4.8),gridspec_kw={'width_ratios':[1,1.35]},layout='constrained')
labels=[f'{i.source} → {i.target}' for i in x.itertuples()];y=np.arange(len(x));h=.26
ax=axs[0]; ax.barh(y-h,x.target_cell_rmse*100,height=h,color='#c76b59',label='Source-only');ax.barh(y,x.median_target_rmse*100,height=h,color='#2776a8',label='Aligned');ax.set(xlabel='SOH RMSE (percentage points)',yticks=y,yticklabels=labels);ax.invert_yaxis()
ax=axs[1];ax.barh(y-h,x.D,height=h,color='#c76b59',label='Source-only');ax.barh(y,x.D_aligned,height=h,color='#2776a8',label='Aligned');ax.barh(y+h,x.D_target,height=h,color='#49976b',label='Target-labelled reference');ax.axvline(1,color='black',ls='--',lw=1);ax.set(xlabel='Minimum risk–waste severity D',yticks=y,yticklabels=[]);ax.invert_yaxis();handles,legend_labels=ax.get_legend_handles_labels();fig.legend(handles,legend_labels,loc='outside upper center',ncol=3,fontsize=8,frameon=False);fig.savefig(p/'shandong_transfer_comparison.png',dpi=300);plt.close(fig)
report='''# JES07 — Shandong reconstructed transfer validation (JES06-F/G continuation)

## Decision
New experiments support the risk–waste diagnostic, but these are not exact reruns of the V5 neural architecture. The new evidence is strongest as a separate sensitivity/extension with an explicitly specified ridge baseline, not as a replacement of V5 numbers. Do not claim deployment safety or exact feature parity. 

## Recovered inputs and eligibility
- PINN4SOH v1 (Wang et al., 2024, https://doi.org/10.5281/zenodo.11046967; original repository https://github.com/wang-fujin/PINN4SOH), 378 applicable CSVs, each with 16 charging features plus capacity; nine mixed TJU files excluded. 
- Shandong primary-use data, 86 cells across 16 protocols (Wang, Gao and Tian, 2025, https://doi.org/10.5281/zenodo.14859405); compact diagnostic audit previously qualified 80, 86 and 86 at 90%, 85%, 80%.
- Recovered PINN4SOH files have no explicit cycle column; one-based row index used. Capacity smoothed by five-centered median with shortened ends, divided by first raw capacity. First crossing >=40 is eligible. Counts differ from V5 (no original JES preprocessing code; do not relabel these as exact replay).

|Fleet|90%|85%|80%|
|---|---:|---:|---:|
'''
count=e[(e.variant=='all16')&(e.status=='eligible')].groupby(['fleet','endpoint']).size().unstack(fill_value=0)
for f,r in count.iterrows():report+=f'|{f}|{int(r.get(90,0))}|{int(r.get(85,0))}|{int(r.get(80,0))}|\n'
report+='''
## Feature compatibility and modeling
Compact Shandong 49,161 feature rows with finite 16 proxies, 20 fewer than all recorded cycles. Filter CC voltage 4.0–4.2 V and current >=95% of observed per-cycle maximum; CV voltage >=4.19 V and current 0.1–0.5 A; >=4 samples each, positive duration and non-negative Q change; repeated timestamps deduplicated keeping last. Sample moments, endpoints for Q and duration, secant slope and natural-log 1 mV/1 mA histogram entropy. These are explicitly proxies: original dense raw traces and preprocessing conventions (especially slope and entropy) unavailable, and sample moments differ under downsampling. All16 and 12-feature sensitivity excluding both slope and both entropy columns.
- Source fit/selection/calibration (60/20/20 rounded), scored target half disjoint from unlabelled target half; 5 deterministic repeated splits. First 10 cycle median baseline, current and trailing 20-cycle mean of raw features and deltas; causal whole-row forward fill, no future fill. Decisions from cycle 15; 5-cycle trailing prediction mean starting at decision cycle. No feature clipping. Ridge alpha chosen from 1, 10, 100 using source selection MSE; feature scaler source fit only. Distinct from original CNN/MMD/CORAL/DANN architecture and full history encoding. Model selection and calibration disjoint. 
- Capped conformal rank Eq. (2); exact running-minimum breakpoint search Eq. (3),(6). 7% and 50% limits illustrative. 200 random tied-score checks against brute-force enumeration passed; source fit/select/cal split disjointness checked 260/260. Predictions are retained as raw regression estimates even when outside [0,1]; no deployment interpretation.
- Cell bootstrap 1,000 shared multinomial draws reweighted within scored halves, 16-protocol block bootstrap for Shandong targets. Feasibility at minimum risk-feasible threshold, exact waste value. Cases with zero resample mass in a split revert to equal weights (rare; not population confidence). Descriptive support, not independent policy validation.
- Diagonal alignment: additional retrospective experiment uses only covariate mean/variance from unlabelled half to standardize target inputs; same source model and calibration. No target outcome labels used in fitting alignment, but eligibility and pre-endpoint truncation are retrospective; not a deployable prospective test. Not CORAL/DANN/MMD. Target-labelled reference: same scored halves, fixed alpha=10, other half split 70/30 fit/calibration. Both controls at 90%.

## Primary results
|Endpoint|Feature set|Infeasible / tested|Bootstrap feasibility range|
|---|---|---:|---:|
'''
for (ep,v),g in d.groupby(['endpoint','variant'],sort=False):report+=f'|{ep}%|{v}|{sum(g.classification=="infeasible")}/{len(g)}|{g.bootstrap_feasible.min():.3f}–{g.bootstrap_feasible.max():.3f}|\n'
report+='''
52 direction/endpoint/feature-set combinations, 260 source-only fits and 1,000 bootstrap resamples per combination. 90% all16: 10/10 infeasible with zero feasible bootstrap draws; 47/50 split-specific searches infeasible (see split table for exact counts). 80% all16: Shandong→TJU-NCM recoverable (D=0.827, bootstrap feasibility 0.998), but 12-feature sensitivity yields D=1.039, 0.277 feasibility support, inconclusive. MIT and XJTU absent at 80% (no eligible cells). 
'''
# corrected count from data rather than fixed
report=report.replace('47/50 split-specific',f'{int(x.split_infeasible.sum())}/50 split-specific')
report+='''

## 90% decision controls
|Method|All16 infeasible|12-feature infeasible|Median D (all16)|Median D (12-feature)|
|---|---:|---:|---:|---:|
'''
for name,g in [('Source only',d[d.endpoint==90]),('Diagonal alignment',a),('Target-labelled reference',c)]:
 u=g[g.variant=='all16'];v=g[g.variant=='no_slope_entropy'];report+=f'|{name}|{sum(u.classification=="infeasible")}/10|{sum(v.classification=="infeasible")}/10|{u.D.median():.3f}|{v.D.median():.3f}|\n'
report+='''
With all16, median of direction-specific median target cell-weighted cycle RMSE falls from 50.288 percentage points to 5.103 (89.85% relative error reduction), but all ten direction mean curves still lack a feasible common margin and median severity rises from 1.527 to 1.578. The target-labelled reference restores empirical feasibility in ten of ten, median D=0.851; nine of ten exceed 95% descriptive bootstrap support, one is inconclusive (0.914). For 12-feature sensitivity, aligned errors fall from 33.037 to 5.343 percentage points; nine directions remain infeasible, one recoverable but inconclusive (bootstrap feasibility 0.725). Target-labelled reference yields 10/10 empirically feasible but uncertainty is wider; no universal guarantee. 
This strengthens the distinction between predictive accuracy and constrained decision feasibility, but the magnitude of source-only error is partly attributable to feature/domain mismatch, so this is intentionally a supplementary pilot. No exact original feature parity or CNN replication is claimed; no evidence that the chemistry itself causes a failure.

## Next actions
1. Run original dense Shandong extractor against matched raw samples, recover original V5 code and confirm exact baseline cohort counts, then rerun all V5 estimator/adaptation families. 
2. Preserve Shandong→TJU-NCM exception and its sensitivity; do not treat all cross-fleet changes as independent evidence. 
3. Compare on a fixed independent confirmation set and assess whether alignment results persist when all fleets use identical feature-processing conventions; check predictive and decision outcomes separately.
4. Finalize V6/V7 only after this audit, declarations and repository DOI. No additional dataset is needed for now.

## Reproduce
Keep archive inputs at the original paths relative to project root or change paths in scripts. First run JES06 audit to generate SOH trajectories. Then:
- python jes07/extract_features.py upload/JES06_Shandong_Compact.zip jes07/shandong_proxy.csv.gz
- OPENBLAS_NUM_THREADS=1 python jes07/run_transfer.py . jes07/results
- OPENBLAS_NUM_THREADS=1 python jes07/check_exact.py . jes07/results
- OPENBLAS_NUM_THREADS=1 python jes07/target_control.py . jes07/results
- OPENBLAS_NUM_THREADS=1 python jes07/target_align.py . jes07/results
- python jes07/build_report.py

Dependencies: Python 3, numpy, pandas, scipy, scikit-learn, matplotlib. The archive includes derived proxy features, cell/split records, main transfer prediction trajectories, exact-test log, results and chart; the original public 107 MB archive and 81 MB compact archive are separate. The two control scripts reproduce their own summary outputs.
'''
Path('jes07/deliver/JES07_Report.md').write_text(report)
