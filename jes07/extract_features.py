"""Compact charging proxy; not a dense-trace equivalence claim. Usage: python extract_features.py compact.zip output.csv.gz"""
import sys, zipfile,gzip
import numpy as np,pandas as pd
z=zipfile.ZipFile(sys.argv[1]); frames=[]
keys=['battery','protocol','cycle']
def summarize(d,var,prefix):
 g=d.groupby(keys,sort=False); agg=g.agg(n=(var,'size'),avg=(var,'mean'),std=(var,'std'),skew=(var,'skew'),first=(var,'first'),last=(var,'last'),t0=('time','first'),t1=('time','last'),q0=('q_charge','first'),q1=('q_charge','last'))
 # bias-corrected sample excess kurtosis (pandas); entropy of probability mass over fixed-width measurement bins (natural logs).
 x=d[var]; mu=g[var].transform('mean'); sd=g[var].transform('std'); d=d.copy();d['fourth']=((x-mu)/sd.replace(0,np.nan))**4
 m4=d.groupby(keys).fourth.sum();n=agg.n
 agg['kurt']=n*(n+1)/((n-1)*(n-2)*(n-3))*m4-3*(n-1)**2/((n-2)*(n-3))
 # bins at 1 mV or 1 mA; sample-based not identical to original
 d['bin']=np.floor(d[var]/.001).astype('int64')
 count=d.groupby(keys+['bin']).size().rename('count').reset_index();count['plogp']=count['count']*np.log(count['count'])
 ent=np.log(n)-count.groupby(keys).plogp.sum()/n
 agg['entropy']=ent
 agg['charge']=agg.q1-agg.q0;agg['time']=agg.t1-agg.t0
 agg['slope']=(agg['last']-agg['first'])/agg['time'].replace(0,np.nan)
 agg=agg.loc[(agg.n>=4)&(agg.time>0)&(agg.charge>=0)]
 return agg[['avg','std','kurt','skew','charge','time','slope','entropy']].rename(columns=lambda x:prefix+x)
for name in z.namelist():
 if not name.endswith('_charging.csv.gz'):continue
 d=pd.read_csv(gzip.GzipFile(fileobj=z.open(name)));d=d[d.step.isin([12,22])].sort_values(keys+['time']).drop_duplicates(keys+['time'],keep='last')
 # CC approximate plateau filter based on observed cycle current max; CV tail requires voltage near cutoff.
 imax=d.groupby(keys).current.transform('max')
 v=d[d.voltage.between(4.0,4.2)&(d.current>=.95*imax)]
 i=d[d.current.between(.1,.5)&(d.voltage>=4.19)]
 a=summarize(v,'voltage','v_').join(summarize(i,'current','i_'),how='inner').reset_index()
 frames.append(a)
F=pd.concat(frames,ignore_index=True)
F.to_csv(sys.argv[2],index=False)
print('compact proxy feature rows',len(F),'unique cells',F.battery.nunique(),'fully finite rows',np.isfinite(F.iloc[:,3:]).all(axis=1).sum(),flush=True)
