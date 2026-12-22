"""Reconstructed, source-only ridge transfer pilot (not original V5 CNN/alignment)."""
import sys, zipfile, pathlib, json, collections, math
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
SOURCE=base/'jes06/original_source/PINN4SOH-v1.zip'
F=pd.read_csv(base/'jes07/shandong_proxy.csv.gz'); E=pd.read_csv(base/'jes06/results/cell_eligibility.csv'); T=pd.read_csv(base/'jes06/results/soh_trajectories.csv.gz')
z=zipfile.ZipFile(SOURCE)
data=collections.defaultdict(dict); meta=[]; cols=None
for n in z.namelist():
 if '/data/' not in n or not n.endswith('.csv'):continue
 a=n.split('/'); k={'HUST data':'HUST','MIT data':'MIT','XJTU data':'XJTU'}.get(a[2]); 
 if a[2]=='TJU data':k={'Dataset_1_NCA_battery':'TJU-NCA','Dataset_2_NCM_battery':'TJU-NCM'}.get(a[3])
 if not k:continue
 d=pd.read_csv(z.open(n));cols=list(d.columns[:-1]);q=d.capacity.to_numpy(); sm=pd.Series(q).rolling(5,center=True,min_periods=1).median().to_numpy()/q[0]
 id='/'.join(a[3:]);data[k][id]=(d.iloc[:,:16].to_numpy(),sm,np.arange(1,len(q)+1),'unknown')
for b,g in T.groupby('battery'):
 g=g.sort_values('cycle'); f=g[['cycle']].merge(F[F.battery==b].drop(columns=['battery','protocol']),on='cycle',how='left');x=f.iloc[:,1:].to_numpy()
 data['Shandong'][str(b)]=(x,g.soh.to_numpy(),g.cycle.to_numpy(),str(g.protocol.iloc[0]))
# fixed prospective feature transform: baseline first ten cycles; first cycle through cycle 10 must be finite after causal forward fill, no past data fill from future.
prepared=collections.defaultdict(dict)
def prepare(x,y,cy,protocol,keep):
 x=np.asarray(x[:,keep],float);x[~np.isfinite(x)]=np.nan
 raw_bad=~np.isfinite(x).all(axis=1)
 # causal whole-row forward fill; ignore all initial cycles until first valid row; require first valid at cycle<=1 for comparability
 x[raw_bad]=np.nan
 x=pd.DataFrame(x).ffill().to_numpy()
 if not np.isfinite(x[:10]).all():return None,int(raw_bad.sum())
 delta=x-np.median(x[:10],axis=0); q=np.hstack([x,delta])
 # representation of each 20-cycle causal history: most recent and trailing mean, no future values.
 hist=pd.DataFrame(q).rolling(20,min_periods=1).mean().to_numpy()
 return (np.hstack([q,hist]),y,cy,protocol),int(raw_bad.sum())
def get_cells(ep,variant):
 keep=np.arange(16) if variant=='all16' else np.array([i for i in range(16) if i not in [6,7,14,15]])
 result={}; audit=[]
 for fleet,ds in data.items():
  result[fleet]={}
  for id,(x,y,cy,p) in ds.items():
   hit=np.flatnonzero(y<=ep/100); L=int(cy[hit[0]]) if len(hit) else 0
   if L<40:
    audit.append([ep,variant,fleet,id,L,'early' if L else 'censored',0]);continue
   ix=np.flatnonzero(cy<L); x=x[ix];y=y[ix];cy=cy[ix]
   a,bad=prepare(x,y,cy,p,keep)
   if a is None:
    audit.append([ep,variant,fleet,id,L,'unsupported_initial_features',bad]);continue
   xx,yy,cc,pp=a;m=cc>=15
   if not np.isfinite(xx[m]).all():
    audit.append([ep,variant,fleet,id,L,'nonfinite',bad]);continue
   result[fleet][id]=(xx[m],yy[m],cc[m],L,pp);audit.append([ep,variant,fleet,id,L,'eligible',bad])
 return result,audit
def flatten(ds,ids):
 return np.concatenate([ds[i][0] for i in ids]),np.concatenate([ds[i][1] for i in ids])
def predict(m,sc,ds,ids):
 out={}
 for id in ids:
  x,y,cy,L,p=ds[id];pred=m.predict(sc.transform(x))
  smooth=pd.Series(pred).rolling(5,min_periods=1).mean().to_numpy()
  out[id]=(smooth,cy,L,p,float(np.mean((pred-y)**2)))
 return out
def cell_events(path,level):
 y,cy,L,p,_=path; m=np.r_[True,y[1:]<np.minimum.accumulate(y)[:-1]]
 # events in increasing threshold: at lowest running minimum first catch
 return (y[m][::-1]-level,cy[m][::-1],L)
def exact(events,weights=None):
 # events list (breakpoint, alarm date, L); weights sum=1
 w=np.repeat(1/len(events),len(events)) if weights is None else np.array(weights)
 b=[];dr=[];dw=[]
 for (g,t,L),wi in zip(events,w):
  waste=1-t/L
  b.extend(g);dr.extend(np.r_[-wi,np.zeros(len(g)-1)]);dw.extend(np.diff(np.r_[0,waste])*wi)
 ix=np.argsort(b,kind='stable');b=np.array(b)[ix];r=1+np.cumsum(np.array(dr)[ix]);v=np.cumsum(np.array(dw)[ix])
 end=np.r_[b[:-1]!=b[1:],True];b=np.r_[-np.inf,b[end]];r=np.r_[1,np.clip(r[end],0,1)];v=np.r_[0,np.clip(v[end],0,1)]
 D=np.maximum(r/.07,v/.50);k=np.argmin(D);k0=np.searchsorted(b,0,side='right')-1
 feas=(r<=.07+1e-10)&(v<=.50+1e-10);cl='direct' if feas[k0] else 'recoverable' if feas.any() else 'infeasible'
 return dict(classification=cl,D=float(D[k]),best_margin=float(b[k]),R_at_source=float(r[k0]),W_at_source=float(v[k0]),R_best=float(r[k]),W_best=float(v[k]),feasible=bool(feas.any()))
def bootstrap(splits,target_ids,n=1000,seed=0,blocks=None):
 # shared multinomial cell weights; re-normalized per scored split, equal split weight; exact risk-bound threshold, then waste at threshold.
 rng=np.random.default_rng(seed);ids=list(target_ids); idx={s:i for i,s in enumerate(ids)}
 if blocks is None:counts=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=n)
 else:
  groups=sorted(set(blocks.values()));B=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=n);counts=B[:,[groups.index(blocks[i]) for i in ids]]
 all_events=[];weights=[]
 for split in splits:
  ss=list(split); ww=counts[:,[idx[i] for i in ss]].astype(float);tot=ww.sum(axis=1); bad=tot==0;ww[bad]=1;tot=ww.sum(axis=1)
  weights.append(ww/tot[:,None]/len(splits));all_events.extend(split.values())
 W=np.hstack(weights);mins=np.array([a[0][0] for a in all_events]);order=np.argsort(mins);cum=np.cumsum(W[:,order],axis=1)
 # first breakpoint reaching >=93% caught; equal-threshold ties included in waste computation
 k=(cum<.93-1e-10).sum(axis=1).clip(max=len(order)-1);threshold=mins[order[k]]
 waste=np.zeros(n)
 for j,(a,t,L) in enumerate(all_events):
  k=np.searchsorted(a,threshold,side='right')-1;v=np.where(k>=0,1-t[k]/L,0);waste+=W[:,j]*v
 return float(np.mean(waste<=.50+1e-10)),np.quantile(waste,[.025,.5,.975]).tolist()
def run():
 audit=[];summ=[];details=[];split_ids=[]
 predfile=out/'target_predictions.csv.gz'
 if predfile.exists():predfile.unlink()
 for ep in [90,85,80]:
  for variant in ['all16','no_slope_entropy']:
   D,a=get_cells(ep,variant);audit+=a
   for k in D:
    if k=='Shandong': continue
    for s,t in [(k,'Shandong'),('Shandong',k)]:
     S,U=D[s],D[t]; sids=sorted(S);tids=sorted(U)
     if min(len(sids),len(tids))<15: continue
     splits=[];results=[]
     for rep in range(5):
      rng=np.random.default_rng(20261221+rep); a=rng.permutation(sids);b=rng.permutation(tids)
      nc=max(1,round(.2*len(a)));nv=max(1,round(.2*len(a)));fit=a[:len(a)-nc-nv];sel=a[len(a)-nc-nv:len(a)-nc];cal=a[-nc:];test=b[len(b)//2:]
      X,Y=flatten(S,fit);sc=StandardScaler().fit(X);XX=sc.transform(X);V,Yv=flatten(S,sel);VV=sc.transform(V)
      models=[]
      for alpha in [1.,10.,100.]:
       m=Ridge(alpha=alpha).fit(XX,Y);models.append((float(np.mean((m.predict(VV)-Yv)**2)),alpha,m))
      err,alpha,m=min(models,key=lambda r:r[0]); cp=predict(m,sc,S,cal);tp=predict(m,sc,U,test);cs=np.sort([np.min(v[0]) for v in cp.values()]);rank=min(math.ceil(.95*(len(cs)+1)),len(cs));g=float(cs[rank-1])
      events={i:cell_events(p,g) for i,p in tp.items()};splits.append(events)
      r=exact(list(events.values()));results.append(r)
      details.append(dict(endpoint=ep,variant=variant,source=s,target=t,split=rep,source_fit=len(fit),source_select=len(sel),source_cal=len(cal),target_scored=len(test),ridge_alpha=alpha,source_selection_rmse=float(np.sqrt(err)),target_cell_rmse=float(np.sqrt(np.mean([p[-1] for p in tp.values()]))),source_level=g,marginal_bound=1-rank/(len(cs)+1),**r))
      for role,ids in [('fit',fit),('select',sel),('cal',cal),('target_scored',test)]:
       split_ids.extend([dict(endpoint=ep,variant=variant,source=s,target=t,split=rep,role=role,cell=i) for i in ids])
      pp=[]
      for id,(pred,cy,L,p,_) in tp.items():
       pp.append(pd.DataFrame(dict(endpoint=ep,variant=variant,source=s,target=t,split=rep,cell=id,cycle=cy,prediction_smoothed=pred,L=L)))
      pd.concat(pp,ignore_index=True).to_csv(predfile,index=False,mode='a',header=not predfile.exists(),compression={'method':'gzip','compresslevel':1})
     ev=[v for q in splits for v in q.values()]; w=[1/(5*len(q)) for q in splits for v in q.values()];r=exact(ev,w);prob,ci=bootstrap(splits,tids,seed=4321)
     block_prob=np.nan
     if t=='Shandong':block_prob,_=bootstrap(splits,tids,seed=4321,blocks={i:U[i][4] for i in tids})
     summ.append(dict(endpoint=ep,variant=variant,source=s,target=t,source_cells=len(S),target_cells=len(U),split_infeasible=sum(q['classification']=='infeasible' for q in results),bootstrap_feasible=prob,bootstrap_minwaste_lo=ci[0],bootstrap_minwaste_median=ci[1],bootstrap_minwaste_hi=ci[2],protocol_bootstrap_feasible=block_prob,**r))
     print(ep,variant,s,t,r['classification'],round(r['D'],3),'bootstrap',prob,flush=True)
   pd.DataFrame(summ).to_csv(out/'directions.csv',index=False);pd.DataFrame(details).to_csv(out/'split_results.csv',index=False);pd.DataFrame(audit,columns=['endpoint','variant','fleet','cell','L','status','missing_rows']).to_csv(out/'eligibility.csv',index=False)
 pd.DataFrame(split_ids).to_csv(out/'split_ids.csv.gz',index=False)
 print('done',len(summ),flush=True)
if __name__=='__main__':run()
