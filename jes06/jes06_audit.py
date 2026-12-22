"""JES06: independent Shandong data audit. Usage: python jes06_audit.py ZIP OUTPUT_DIR"""
import sys, pathlib,zipfile,gzip,json
import numpy as np,pandas as pd
from scipy.stats import beta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
z=zipfile.ZipFile(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_csv(gzip.GzipFile(fileobj=z.open(n)))
report=pd.read_csv(z.open('processing_report.csv')); report.to_csv(out/'processing_report.csv',index=False)
S=pd.concat([read(n).assign(source_file=n.split('_')[0]) for n in z.namelist() if n.endswith('_steps.csv.gz')],ignore_index=True)
# step 15, scheduled diagnostic cycles; inspect failed conditions rather than use operating discharges
D=S[(S.step==15)&(S.cycle%5==1)].copy()
D['valid']=(D.current_mean.between(-.50,-.46)&D.voltage_start.ge(4.1)&D.voltage_end.between(2.95,3.05)&D.discharge_capacity_end.gt(0)&D.duration_s.gt(60))
D['capacity_Ah']=D.discharge_capacity_end
D.to_csv(out/'diagnostic_discharge_audit.csv',index=False)
elig=[]; tr=[]
for b,s in D.groupby('battery'):
 s=s.sort_values('cycle'); good=s[s.valid]
 initial=good.iloc[0].capacity_Ah
 x=good.cycle.to_numpy();q=good.capacity_Ah.to_numpy()/initial
 # interpolate only within bracketed dates, no extrapolation; centered 5 operating-cycle median, manuscript definition.
 cy=np.arange(x[0],x[-1]+1); soh=np.interp(cy,x,q)
 sm=pd.Series(soh).rolling(5,center=True,min_periods=1).median().to_numpy()
 p=int(s.protocol.iloc[0]); row=dict(battery=b,protocol=p,source_file=s.source_file.iloc[0],diagnostics=len(s),valid_diagnostics=len(good),first_cycle=int(x[0]),last_cycle=int(x[-1]),initial_Ah=initial,last_soh=q[-1],min_soh=min(q),upward_gt_1pp=int(sum(np.diff(q)>.01)),max_gap=int(max(np.diff(x),default=0)))
 tr.append(pd.DataFrame(dict(battery=b,protocol=p,cycle=cy,soh_interp=soh,soh=sm)))
 for e in [.90,.85,.80]:
  hit=cy[sm<=e]; L=int(hit[0]) if len(hit) else None
  raw=x[q<=e]; rawL=int(raw[0]) if len(raw) else None
  # persistent diagnostic sensitivity (two successive qualified checkups <= threshold)
  k=np.where((q[:-1]<=e)&(q[1:]<=e))[0]; pers=int(x[k[0]]) if len(k) else None
  row.update({f'L{int(e*100)}':L,f'status{int(e*100)}':'right_censored' if L is None else 'eligible' if L>=40 else 'early',f'direct{int(e*100)}':rawL,f'persistent{int(e*100)}':pers})
 elig.append(row)
E=pd.DataFrame(elig);T=pd.concat(tr,ignore_index=True)
E.to_csv(out/'cell_eligibility.csv',index=False);T.to_csv(out/'soh_trajectories.csv.gz',index=False)
# Inspect physical voltage / CV sample windows independently, without treating sparse statistics as exact raw features.
frames=[]
keys=['battery','protocol','cycle']
for n in z.namelist():
 if not n.endswith('_charging.csv.gz'):continue
 C=read(n)
 C=C[C.step.isin([12,22])].sort_values(keys+['time'])
 C['ordered']=C.groupby(keys).time.diff().fillna(1).gt(0)
 A=C.groupby(keys).agg(step=('step','first'),n_charge=('time','size'),charge_start_v=('voltage','first'),charge_end_v=('voltage','last'),strict_time_order=('ordered','all'))
 V=C[C.voltage.between(4.0,4.2)].groupby(keys).voltage.agg(['size','min','max']).rename(columns={'size':'n_voltage','min':'vmin','max':'vmax'})
 I=C[C.current.between(.1,.5)&C.voltage.ge(4.19)].groupby(keys).current.agg(['size','min','max']).rename(columns={'size':'n_current','min':'imin','max':'imax'})
 A=A.join(V).join(I)
 A[['n_voltage','n_current']]=A[['n_voltage','n_current']].fillna(0).astype(int)
 A['voltage_span']=A.vmax-A.vmin;A['current_span']=A.imax-A.imin
 A['voltage_support']=A.n_voltage.ge(4)&A.vmin.le(4.02)&A.vmax.ge(4.18)
 A['current_support']=A.n_current.ge(4)&A.imin.le(.12)&A.imax.ge(.48)
 frames.append(A.reset_index())
F=pd.concat(frames,ignore_index=True);F['both_support']=F.voltage_support&F.current_support&F.strict_time_order
F.to_csv(out/'charging_window_audit.csv.gz',index=False)
# Include missing charge cycles and exclude endpoint-ineligible cells.
win=[]
for e in (90,85,80):
 t=T.merge(E[['battery',f'L{e}',f'status{e}']],on='battery')
 t=t[(t[f'status{e}']=='eligible') & (t.cycle<t[f'L{e}'])]
 a=t.merge(F[['battery','cycle','both_support']],on=['battery','cycle'],how='left')
 a['both_support']=a.both_support.eq(True)
 win.append(dict(endpoint=e,expected_cycles=len(a),supported_cycles=int(a.both_support.sum()),fraction=a.both_support.mean(),fully_supported_cells=int(a.groupby('battery').both_support.all().sum()),eligible_cells=a.battery.nunique(),min_cell_fraction=a.groupby('battery').both_support.mean().min()))
pd.DataFrame(win).to_csv(out/'endpoint_window_support.csv',index=False)
print(pd.DataFrame(win).to_string(index=False))
print('diagnostics',len(D),D.valid.sum(),'bad',D[~D.valid][['battery','cycle','voltage_start','capacity_Ah']].to_dict('records'))
print('eligibility', {e:E[f'status{e}'].value_counts().to_dict() for e in (90,85,80)})
print('initial',E.initial_Ah.describe().to_dict(),'last',E.last_soh.describe().to_dict(),'upward',E.upward_gt_1pp.sum(),'missing',E.max_gap.value_counts().to_dict())
print('charge',F.groupby('step')[['voltage_support','current_support','both_support']].agg(['sum','mean']).to_string())
print('charge count',len(F),'strict',F.strict_time_order.sum(),'n_v',F.n_voltage.describe().to_dict(),'n_i',F.n_current.describe().to_dict())
# exact binomial descriptive independent-cell model intervals for eligibility, not population estimates for selected protocols
summary=[]
for e in (90,85,80):
 k=(E[f'status{e}']=='eligible').sum();n=len(E);p=E[f'persistent{e}'].ge(40).sum()
 summary.append(dict(endpoint=e,n=n,eligible=k,early=(E[f'status{e}']=='early').sum(),censored=(E[f'status{e}']=='right_censored').sum(),direct_eligible=E[f'direct{e}'].ge(40).sum(),persistent_eligible=p,lower=beta.ppf(.025,k,n-k+1) if k else 0,upper=beta.ppf(.975,k+1,n-k) if k<n else 1))
pd.DataFrame(summary).to_csv(out/'endpoint_summary.csv',index=False)
P=E.groupby('protocol').agg(cells=('battery','size'),eligible90=('status90',lambda a:(a=='eligible').sum()),eligible85=('status85',lambda a:(a=='eligible').sum()),eligible80=('status80',lambda a:(a=='eligible').sum())).reset_index();P.to_csv(out/'protocol_summary.csv',index=False)
# figures
fig,ax=plt.subplots(figsize=(8,4.5))
for b,t in T.groupby('battery'):ax.plot(t.cycle,t.soh*100,lw=.55,alpha=.45,color='#2171a5')
for e in (90,85,80):ax.axhline(e,color='gray',lw=.8,ls='--');ax.text(1450,e,str(e)+'%',va='center',fontsize=8)
ax.set(xlabel='Recorded cycle index (diagnostics included)',ylabel='SOH (% of initial diagnostic capacity)',xlim=(0,1530));fig.tight_layout();fig.savefig(out/'shandong_soh.png',dpi=300);plt.close(fig)
print(pd.DataFrame(summary).to_string(index=False)); print(P.to_string(index=False))
