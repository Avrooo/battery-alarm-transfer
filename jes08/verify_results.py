from pathlib import Path
import pandas as pd,numpy as np
p=Path('jes08/results')
r=pd.read_csv(p/'splits.csv');a=pd.read_csv(p/'cnn_splits.csv');b=pd.read_csv(p/'full_alignment/cnn_splits.csv')
assert len(r)==1500 and len(a[a.method=='source_only'])==150 and len(b)==150
assert r[['rmse','D','source_level']].notna().all().all()
assert np.isfinite(b[['D','rmse','source_level']]).all().all()
assert pd.read_csv(p/'split_audit.csv').passed.sum()==150
m=a[a.method!='source_only'].merge(b[b.split==0],on=['source','target','method','split'],suffixes=('_pilot','_full'))
assert len(m)==30
for col in ['D','rmse','source_level']:assert np.array_equal(m[col+'_pilot'],m[col+'_full'])
co=pd.read_csv(p/'cohort.csv');assert (co.eligible==co.paired).all() and co.groupby('variant').paired.sum().eq(415).all()
print('PASS: 1,500 ridge split evaluations, 300 unique neural directional split evaluations, 150 disjoint partition audits, 30 repeated neural pilot split checks (identical D/RMSE/calibration level), 415 paired cells.')
