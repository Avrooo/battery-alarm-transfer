from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('jes08/results');dest=Path('jes08/deliver')
r=pd.read_csv(p/'directions.csv');c=pd.read_csv(p/'cnn_directions.csv');a=pd.read_csv(p/'full_alignment/cnn_directions.csv')
c=pd.concat([c[c.method=='source_only'],a],ignore_index=True)
for d in [r,c]:d['group']=np.where((d.source=='Shandong')|(d.target=='Shandong'),'Shandong','Original')
c['variant']=c.method
def stat(d):return d.groupby(['variant','group','method'],sort=False).agg(n=('D','size'),infeasible=('feasible',lambda v:(~v).sum()),supported_I=('bootstrap_feasible',lambda v:(v<=.05).sum()),supported_F=('bootstrap_feasible',lambda v:(v>=.95).sum()),median_RMSE_pp=('rmse',lambda v:100*v.median()),median_D=('D','median'),split_infeasible=('split_infeasible','sum')).reset_index()
R=stat(r);C=stat(c);R.to_csv(p/'ridge_summary.csv',index=False);C.to_csv(p/'neural_summary.csv',index=False)
s=c[(c.method=='source_only')&(c.group=='Shandong')][['source','target','rmse','D','feasible']].rename(columns={'rmse':'source_rmse','D':'source_D','feasible':'source_feasible'})
a=c[c.method!='source_only'].merge(s,on=['source','target']);a['rmse_improved']=a.rmse<a.source_rmse;a['severity_improved']=a.D<a.source_D;a['rmse_improved_but_infeasible']=a.rmse_improved&~a.feasible
a.to_csv(p/'neural_accuracy_decision_pairs.csv',index=False)
q=a.groupby('method').agg(rmse_improved=('rmse_improved','sum'),severity_improved=('severity_improved','sum'),rmse_improved_but_infeasible=('rmse_improved_but_infeasible','sum')).reset_index();q.to_csv(p/'neural_accuracy_decision_summary.csv',index=False)
labels=['All 16','Absolute CV6','Relative CV6','Relative Q/time','Age only','CNN source only','CNN + MMD','CNN + CORAL','CNN + DANN']
vs=['all16','CV6_absolute','CV6_relative','Qtime_relative','age_only']
rs=R[(R.group=='Shandong')&(R.method=='source_only')].set_index('variant').loc[vs]
cs=C[C.group=='Shandong'].set_index('method').loc[['source_only','mmd','coral','dann']]
vals=pd.concat([rs,cs]);y=np.arange(len(labels))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(7.7,4.4),gridspec_kw={'width_ratios':[1.24,1.]})
colors=['#317d81']*5+['#c47738']*4
for ax,col,lab,fmt,lim in [(axs[0],'median_RMSE_pp','Median target SOH RMSE (percentage points)','{:.1f}',max(vals.median_RMSE_pp)*1.22),(axs[1],'infeasible','Infeasible directions (of 10)','{:.0f}',11.2)]:
 w=vals[col].to_numpy();ax.barh(y,w,color=colors,height=.63)
 for yi,wi in zip(y,w):ax.text(wi+lim*.013,yi,fmt.format(wi),va='center',fontsize=8)
 ax.set_xlim(0,lim);ax.set_xlabel(lab,fontsize=8.5);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.set_yticks(y);ax.invert_yaxis();ax.tick_params(axis='y',length=0)
axs[0].set_yticklabels(labels);axs[1].set_yticklabels(['']*len(labels));axs[1].set_xticks([0,2,4,6,8,10])
for ax in axs:ax.axhline(4.5,color='#888888',lw=.6)
fig.subplots_adjust(left=.26,right=.97,bottom=.15,top=.96,wspace=.25);fig.savefig(p/'JES08_feature_neural_comparison.png',dpi=1000);plt.close(fig)
def tab(d):
 rows=['| Representation/method | Group | Infeasible | Supported I | Supported F | Median RMSE (pp) | Median D |','|---|---|---:|---:|---:|---:|---:|']
 for _,x in d.iterrows():rows.append(f"| {x.variant} | {x.group} | {int(x.infeasible)}/{int(x.n)} | {int(x.supported_I)} | {int(x.supported_F)} | {x.median_RMSE_pp:.2f} | {x.median_D:.3f} |")
 return '\n'.join(rows)
text="""# JES08 — Feature comparability, alternative estimators and neural adaptation audit

## Decision

The independent reconstruction supports the central distinction between predictive SOH accuracy and joint miss–waste feasibility. Feature engineering sometimes restores feasibility. The original V5 code, exact cell lists, estimator hyperparameters and dense Shandong traces remain unavailable. Retain the original results separately from JES06–JES08. V8 is a working manuscript, not an exact-replication or deployment qualification certificate.

## A. Recoverable evidence and compatibility

PINN4SOH v1 (Wang et al., 2024, https://doi.org/10.5281/zenodo.11046967) has 378 relevant per-cell CSVs (16 charging features plus capacity, no explicit cycle column). Shandong primary-use data (Wang, Gao and Tian, 2025, https://doi.org/10.5281/zenodo.14859405) are represented by compact records and JES06 diagnostic trajectories. The public preprocessing repository https://github.com/wang-fujin/Battery-dataset-preprocessing-code-library supplies class functions and illustrative windows, not the authors' JES V5 training code or complete production feature conventions. Files inspected and hashes are recorded in results/upstream_provenance.csv.

Per-cell first-ten-cycle feature medians, then fleet medians, reveal HUST 3.4525 V and MIT 3.4482 V versus Shandong 4.0760 V, TJU-NCA 4.0999 V, TJU-NCM 4.0984 V and XJTU 4.0958 V. Absolute charging features differ in voltage support, capacity, protocol and sampling. CV current means are closer but moment, charge, time and current-window differences still confound physical equivalence. No dense-trace parity claim is warranted.

Capacity normalization audit tested first raw, first smoothed, first-five median and first-ten median. None matches every V5 count. First raw gives HUST 77, MIT 115, TJU-NCA 53, TJU-NCM 39, XJTU 51 at 90%, vs V5 77/115/53/38/53. All five representations use identical 415-cell cohort: 335 original + 80 Shandong. Eligibility uses retrospective centered five-point capacity smoothing and minimum endpoint cycle 40.

### Compact trace density sensitivity

Preserve first and last observations of each filtered CC/CV window and retain every second or fourth interior sample. Compare against available compact data, not missing dense traces. Fourfold thinning retains 47,841/49,167 CC and 49,164/49,164 CV windows with at least four observations. Median relative CC and CV standard-deviation changes are 33.2% and 22.2%; mean changes 0.26% and 2.04%. Charge increment and duration are identical by construction (endpoint preservation), not evidence of equivalence to raw boundaries.

## B. Paired ridge experiment

Fixed five representations: all16 JES07 representation; six CV features (mean, std, kurtosis, skew, charge, duration) with absolute values and early-life deltas; CV-relative (mean/std relative to first-ten-cycle median, differences in kurtosis/skew, log charge/time ratios); four CC/CV charge/duration log ratios; log age and its square. For charging features, latest and causal 20-cycle mean, with whole-row causal forward-fill. Age is a negative control, not an operational recommendation. Cell-disjoint 60/20/20 source split, half target scored, five deterministic repeated splits, source-only scaling and ridge selection from alpha 1/10/100. Target-labelled reference fits on 70% of unscored half and calibrates on remaining 30%; alpha 10. 300 direction–representation–method combinations, 1,500 split evaluations. 150/150 unique source/target partition audits passed; 1,000 shared cell bootstrap draws per direction; Shandong target protocol-block bootstrap recorded.

"""+tab(R[R.method=='source_only'])+"""

### Target-labelled reference (not prospective validation)

"""+tab(R[R.method=='target_labelled'])+"""

Relative CV restores Shandong→TJU-NCM (D = 0.836, bootstrap feasibility 1.000) and gives inconclusive recovery for Shandong→XJTU (D = 0.942, support 0.824). Relative Q/time also restores TJU-NCM. Age-only performs surprisingly well for some directions; do not infer exclusive feature or chemistry causation. The 16-feature target-labelled reference restores all 30 directions; reduced feature sets and age-only often remain infeasible even with target labels, indicating a representation-dependent limitation.

## C. Independent V5-style CNN and alignment

Reconstructed 20-cycle windows of 16 features and 16 first-ten-cycle median deltas; first-cycle padding; source-fit standardization; two 16-channel kernel-3 convolutions, ReLU, average pooling, 64-unit layer, 32-unit regression hidden layer, output offset 0.95; Adam learning rate 0.001, 32-cycle minibatches, 1,500 steps, gradient clipping 5, source-validation checkpoint choice among steps 500, 1000, 1500. Details beyond manuscript were chosen here, not recovered V5 settings. Source-only fits shared across target directions within source and split (30 distinct fits, 150 directional split evaluations). Three neural adaptation losses trained for 10 Shandong directions over five repetitions (150 distinct fits): biased three-bandwidth RBF MMD, Deep CORAL covariance mean-squared difference/4, DANN gradient reversal with a 32-hidden-unit domain classifier and cross-entropy. Fixed 0.1 weight is a sensitivity setting, not tuned; no claim of best achievable alignment. Target covariates only from unscored cells; target outcome labels not used in fitting alignment but eligibility and truncation are retrospective. Source calibration and exact breakpoint search as JES07.

"""+tab(C)+"""

V5 classification versus reconstructed source CNN (feasible vs infeasible): agreement 18/20. Both discrepant directions (MIT→HUST, TJU-NCA→XJTU) were recoverable in V5 but not in reconstructed source-only CNN. V5 used selected model/adaptation families and different cohort lists; exact agreement is not expected. Original 16/20 remain historical manuscript values; do not silently replace.

| Alignment method | Improved target RMSE vs CNN source (of 10) | Improved D (of 10) | Improved RMSE but still infeasible |
|---|---:|---:|---:|
"""
for _,x in q.iterrows():text+=f"| {x.method} | {x.rmse_improved} | {x.severity_improved} | {x.rmse_improved_but_infeasible} |\n"
text+="""
## D. Submission and reproducibility boundary

- Stronger evidence: the central finding is not restricted to ridge or absolute features. Feasibility varies with representation, adaptation and population; report exceptions.
- Exact feature parity remains unresolved; thinning assesses sensitivity to further thinning only. Dense Shandong raw trace sample and original feature extraction conventions are needed.
- Exact V5 reproduction remains blocked by unavailable original code, cohort inclusion IDs and seeds/hyperparameters. Neural implementation is independently executable; no additional fleet required.
- Supplementary claims remain retrospective and conditional on observed endpoints. Bootstrap support is descriptive, not a population confidence guarantee; repetitions/directions reuse cells. No safety, regulatory, field-pack or causal chemistry conclusion.
- For submission, recover original archive and qualify dense parity, or explicitly position independently reproduced experiments as primary evidence and Shandong as sensitivity evidence. Freeze analysis and create repository DOI.

## Reproduction

Run commands in README from project root retaining the original input archive paths. Requirements: numpy, pandas, scipy, scikit-learn, matplotlib, PyTorch (tested 2.6.0+cpu). The full alignment run repeats split 0 of the pilot; do not count it twice.
"""
(dest/'JES08_Report.md').write_text(text)
print(R.to_string(index=False));print(C.to_string(index=False));print(q.to_string(index=False))
