"""JES08: six-fleet paired source-only ridge and target-label reference. Not original V5 replay."""
import sys,pathlib,math,json
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
root=pathlib.Path(sys.argv[1]).resolve(); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'jes07'))
import run_transfer as rt
variants=['all16','CV6_absolute','CV6_relative','Qtime_relative','age_only']
def prep(x,y,cy,p,variant):
 if variant=='all16':return rt.prepare(x,y,cy,p,np.arange(16))[0]
 if variant=='age_only':
  q=np.log1p(cy[:,None]);return (np.hstack([q,q*q]),y,cy,p)
 keep={'CV6_absolute':np.arange(8,14),'CV6_relative':np.arange(8,14),'Qtime_relative':np.array([4,5,12,13])}[variant]
 x=np.asarray(x[:,keep],float); x[~np.isfinite(x).all(axis=1)]=np.nan;x=pd.DataFrame(x).ffill().to_numpy()
 if len(x)<10 or not np.isfinite(x).all():return None
 b=np.median(x[:10],axis=0)
 if variant=='CV6_absolute':q=np.hstack([x,x-b])
 elif variant=='CV6_relative':
  # current moments: change in mean/std, skew and kurtosis; positive charge/time ratios.
  if np.min(x[:,4:])<=0 or np.min(b[4:])<=0:return None
  q=np.column_stack([(x[:,:2]-b[:2])/np.maximum(np.abs(b[:2]),1e-6),x[:,2:4]-b[2:4],np.log(x[:,4:]/b[4:])])
 else:
  if np.min(x)<=0 or np.min(b)<=0:return None
  q=np.log(x/b)
 h=pd.DataFrame(q).rolling(20,min_periods=1).mean().to_numpy()
 return np.hstack([q,h]),y,cy,p
def cells(v):
 D={}
 for f,ds in rt.data.items():
  D[f]={}
  for i,(x,y,c,p) in ds.items():
   hit=np.flatnonzero(y<=.90)
   if not len(hit) or c[hit[0]]<40:continue
   L=c[hit[0]]; ix=c<L
   a=prep(x[ix],y[ix],c[ix],p,v)
   if a is None:continue
   xx,yy,cc,pp=a;m=cc>=15
   if np.isfinite(xx[m]).all():D[f][i]=(xx[m],yy[m],cc[m],L,pp)
 return D
def fit(S,fit,sel):
 X,Y=rt.flatten(S,fit); sc=StandardScaler().fit(X);XX=sc.transform(X)
 V,Yv=rt.flatten(S,sel);VV=sc.transform(V)
 a=[]
 for alpha in (1,10,100):
  m=Ridge(alpha=alpha).fit(XX,Y);a.append((np.mean((m.predict(VV)-Yv)**2),alpha,m))
 err,alpha,m=min(a,key=lambda x:x[0]);return m,sc,alpha
def eval_model(m,sc,S,cal,U,test):
 cp=rt.predict(m,sc,S,cal);tp=rt.predict(m,sc,U,test)
 cs=np.sort([np.min(p[0]) for p in cp.values()]);g=cs[min(math.ceil(.95*(len(cs)+1)),len(cs))-1]
 ev={i:rt.cell_events(p,g) for i,p in tp.items()}
 return ev,float(np.sqrt(np.mean([p[-1] for p in tp.values()]))),g,rt.exact(list(ev.values()))
summ=[];details=[];audit=[]
# Keep identical eligible cohort for all feature variants to permit paired comparisons.
Ds={v:cells(v) for v in variants}; inter={f:set.intersection(*(set(Ds[v][f]) for v in variants)) for f in Ds[variants[0]]}
for v in variants:
 for f,ds in Ds[v].items():
  audit.append(dict(variant=v,fleet=f,eligible=len(ds),paired=len(inter[f])))
pd.DataFrame(audit).to_csv(out/'cohort.csv',index=False)
for v in variants:
 D={f:{i:ds[i] for i in sorted(inter[f])} for f,ds in Ds[v].items()}
 fs=sorted(D); cache={}; reference={}
 for rep in range(5):
  for f,S in D.items():
   ids=sorted(S);rng=np.random.default_rng(20261221+rep);a=rng.permutation(ids);n=round(.2*len(a));fit_ids=a[:-2*n];sel=a[-2*n:-n];cal=a[-n:]
   m,sc,alpha=fit(S,fit_ids,sel);cache[f,rep]=(m,sc,alpha,cal)
 for s in fs:
  for t in fs:
   if s==t:continue
   S,U=D[s],D[t];sids=sorted(S);tids=sorted(U); events={'source_only':[],'target_labelled':[]}; rms={k:[] for k in events}; splitD={k:[] for k in events}
   for rep in range(5):
    rng=np.random.default_rng(20261221+rep);a=rng.permutation(sids);b=rng.permutation(tids);un=b[:len(b)//2];test=b[len(b)//2:]
    m,sc,alpha,cal=cache[s,rep]
    for kind in events:
     if kind=='target_labelled':
      n=max(1,round(.3*len(un)));X,Y=rt.flatten(U,un[:-n]);sc=StandardScaler().fit(X);m=Ridge(alpha=10).fit(sc.transform(X),Y);cal=un[-n:];alpha=10;A=U
     else:A=S
     ev,rmse,g,r=eval_model(m,sc,A,cal,U,test);events[kind].append(ev);rms[kind].append(rmse);splitD[kind].append(r['D'])
     details.append(dict(variant=v,source=s,target=t,method=kind,split=rep,source_level=g,rmse=rmse,alpha=alpha,n_test=len(test),**r))
   for kind,ls in events.items():
    r=rt.exact([z for q in ls for z in q.values()],[1/(5*len(q)) for q in ls for z in q]);p,ci=rt.bootstrap(ls,tids,seed=4321)
    block=None
    if t=='Shandong':block,_=rt.bootstrap(ls,tids,seed=4321,blocks={i:U[i][4] for i in tids})
    summ.append(dict(variant=v,source=s,target=t,method=kind,source_cells=len(S),target_cells=len(U),rmse=np.median(rms[kind]),split_infeasible=sum(x>1+1e-9 for x in splitD[kind]),bootstrap_feasible=p,protocol_bootstrap_feasible=block,**r))
  pd.DataFrame(summ).to_csv(out/'directions.csv',index=False)
  pd.DataFrame(details).to_csv(out/'splits.csv',index=False)
 print('done',v,len(summ),flush=True)
