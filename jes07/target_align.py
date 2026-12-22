"""Unsupervised diagonal source-target standardization; independent unlabeled target half, no scoring labels for fitting."""
from run_transfer import *
R=[]
for variant in ['all16','no_slope_entropy']:
 D,_=get_cells(90,variant)
 for s in D:
  for t in D:
   if s==t or (s!='Shandong' and t!='Shandong'):continue
   S,U=D[s],D[t];ids=sorted(U);splits=[];rs=[];errs=[]
   for rep in range(5):
    rng=np.random.default_rng(20261221+rep);a=rng.permutation(sorted(S));b=rng.permutation(ids)
    nc=max(1,round(.2*len(a)));nv=nc;fit=a[:len(a)-nc-nv];sel=a[len(a)-nc-nv:len(a)-nc];cal=a[-nc:];unl=b[:len(b)//2];test=b[len(b)//2:]
    X,Y=flatten(S,fit);sc=StandardScaler().fit(X);XX=sc.transform(X);V,Yv=flatten(S,sel);VV=sc.transform(V)
    models=[]
    for alpha in [1.,10.,100.]:
     m=Ridge(alpha=alpha).fit(XX,Y);models.append((float(np.mean((m.predict(VV)-Yv)**2)),alpha,m))
    _,_,m=min(models,key=lambda q:q[0])
    cp=predict(m,sc,S,cal);cs=np.sort([np.min(v[0]) for v in cp.values()]);rank=min(math.ceil(.95*(len(cs)+1)),len(cs));g=float(cs[rank-1])
    # fit target moment normalization using feature covariates only
    tx=np.concatenate([U[i][0] for i in unl]);ts=StandardScaler().fit(tx)
    tp=predict(m,ts,U,test);errs.append(np.sqrt(np.mean([p[-1] for p in tp.values()])))
    ev={i:cell_events(p,g) for i,p in tp.items()};splits.append(ev);rs.append(exact(list(ev.values())))
   ev=[v for q in splits for v in q.values()];w=[1/(5*len(q)) for q in splits for v in q.values()];r=exact(ev,w);prob,ci=bootstrap(splits,ids,seed=4321)
   R.append(dict(endpoint=90,variant=variant,source=s,target=t,bootstrap_feasible=prob,split_infeasible=sum(q['classification']=='infeasible' for q in rs),median_target_rmse=np.median(errs),**r))
   print(variant,s,t,'diagonal alignment',r['classification'],round(r['D'],3),'rmse',round(np.median(errs),3),flush=True)
 pd.DataFrame(R).to_csv(out/'diagonal_alignment.csv',index=False)
