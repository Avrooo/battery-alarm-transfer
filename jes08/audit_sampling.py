"""Compact-only thinning stress (not a match to dense original traces)."""
import sys,pathlib,zipfile,gzip
import numpy as np,pandas as pd
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);keys=['battery','protocol','cycle']
z=zipfile.ZipFile(root/'upload/JES06_Shandong_Compact.zip')
allrows=[]
for name in z.namelist():
 if not name.endswith('_charging.csv.gz'):continue
 d=pd.read_csv(gzip.GzipFile(fileobj=z.open(name)));d=d[d.step.isin([12,22])].sort_values(keys+['time']).drop_duplicates(keys+['time'],keep='last')
 imax=d.groupby(keys).current.transform('max')
 for typ,x,var in [('CC',d[d.voltage.between(4.,4.2)&(d.current>=.95*imax)],'voltage'),('CV',d[d.current.between(.1,.5)&(d.voltage>=4.19)],'current')]:
  def stats(a):
   g=a.groupby(keys);q=g.agg(n=(var,'size'),avg=(var,'mean'),std=(var,'std'),skew=(var,'skew'),q0=('q_charge','first'),q1=('q_charge','last'),t0=('time','first'),t1=('time','last'))
   q['Q']=q.q1-q.q0;q['duration']=q.t1-q.t0
   return q[['n','avg','std','skew','Q','duration']]
  base=stats(x);idx=x.groupby(keys).cumcount();rev=x.groupby(keys).cumcount(ascending=False)
  for factor in [2,4]:
   a=x[(idx%factor==0)|(rev==0)];v=stats(a)
   e=base.join(v,lsuffix='_base',rsuffix='_thin');e['window']=typ;e['factor']=factor;e=e.reset_index()
   allrows.append(e)
d=pd.concat(allrows,ignore_index=True);d.to_csv(out/'thinning_cycle_audit.csv.gz',index=False)
rows=[]
for (w,f),g in d.groupby(['window','factor']):
 b=g.n_base>=4; valid=b&(g.n_thin>=4); v=g[valid]
 for col in ['avg','std','skew','Q','duration']:
  err=(v[col+'_thin']-v[col+'_base']).abs();rel=err/v[col+'_base'].abs().replace(0,np.nan)
  rows.append(dict(window=w,factor=f,feature=col,eligible_base=b.sum(),eligible_thinned=valid.sum(),median_abs_error=err.median(),p95_abs_error=err.quantile(.95),median_relative_error=rel.median(),p95_relative_error=rel.quantile(.95)))
pd.DataFrame(rows).to_csv(out/'thinning_summary.csv',index=False)
