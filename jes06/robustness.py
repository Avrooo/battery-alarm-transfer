import pandas as pd,numpy as np,sys
from pathlib import Path
p=Path(sys.argv[1]); D=pd.read_csv(p/'diagnostic_discharge_audit.csv'); E=pd.read_csv(p/'cell_eligibility.csv'); pairs=[]
# diagnostic cross-check using duration and current against recorded capacity
D['integrated_capacity_approx_Ah']=-D.current_mean*D.duration_s/3600
D['relative_abs_discrepancy']=(D.integrated_capacity_approx_Ah-D.capacity_Ah).abs()/D.capacity_Ah
D[['battery','cycle','valid','capacity_Ah','integrated_capacity_approx_Ah','relative_abs_discrepancy']].to_csv(p/'diagnostic_capacity_crosscheck.csv',index=False)
print('capacity check qualified median/max relative discrepancy',D[D.valid].relative_abs_discrepancy.describe().to_dict())
for rule in ['baseline_first','baseline_median_first3','nominal_2.4Ah','start_v_4.0','include_flagged_low_start']:
 for b,d in D.groupby('battery'):
  d=d.sort_values('cycle')
  if rule=='start_v_4.0': d=d[d.current_mean.between(-.50,-.46)&d.voltage_start.ge(4.0)&d.voltage_end.between(2.95,3.05)&d.duration_s.gt(60)]
  elif rule=='include_flagged_low_start': d=d[d.current_mean.between(-.50,-.46)&d.voltage_end.between(2.95,3.05)&d.duration_s.gt(60)]
  else:d=d[d.valid]
  base=d.capacity_Ah.iloc[0] if rule not in ['baseline_median_first3','nominal_2.4Ah'] else d.capacity_Ah.iloc[:3].median() if rule=='baseline_median_first3' else 2.4
  x=d.cycle.to_numpy();q=d.capacity_Ah.to_numpy()/base;cy=np.arange(x[0],x[-1]+1);sm=pd.Series(np.interp(cy,x,q)).rolling(5,center=True,min_periods=1).median().to_numpy()
  for e in [90,85,80]:
   hit=cy[sm<=e/100]; L=int(hit[0]) if len(hit) else None
   pairs.append(dict(rule=rule,battery=b,endpoint=e,cycle=L,status='censored' if L is None else 'eligible' if L>=40 else 'early'))
P=pd.DataFrame(pairs);P.to_csv(p/'capacity_sensitivity_cells.csv',index=False);s=P.groupby(['rule','endpoint','status']).size().unstack(fill_value=0);print(s.to_string());s.to_csv(p/'capacity_sensitivity_summary.csv')
# group bootstrap: protocol blocks as sensitivity to protocol-mix uncertainty; conditional on observed 16 groups, not guarantee
rng=np.random.default_rng(20261221); blocks=E.groupby('protocol');groups=list(blocks.groups);B=[]
for e in (90,85,80):
 vals=np.array([[(blocks.get_group(g)[f'status{e}']=='eligible').sum(),len(blocks.get_group(g))] for g in groups]); draw=vals[rng.integers(len(groups),size=(10000,len(groups)))].sum(axis=1);rat=draw[:,0]/draw[:,1];B.append(dict(endpoint=e,block_bootstrap_low=np.quantile(rat,.025),block_bootstrap_high=np.quantile(rat,.975),largest_protocol_fraction=vals[:,1].max()/len(E)))
pd.DataFrame(B).to_csv(p/'protocol_bootstrap.csv',index=False);print(B)
