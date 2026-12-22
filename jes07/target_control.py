"""Target-labelled reference on same scored splits; fixed alpha and disjoint fit/calibration/test."""
from run_transfer import *
R=[]
for variant in ['all16','no_slope_entropy']:
 D,_=get_cells(90,variant)
 for s in D:
  for t in D:
   if s==t or (s!='Shandong' and t!='Shandong'):continue
   S,U=D[s],D[t];ids=sorted(U);splits=[];rs=[]
   for rep in range(5):
    rng=np.random.default_rng(20261221+rep);rng.permutation(sorted(S));b=rng.permutation(ids)
    train=b[:len(b)//2];test=b[len(b)//2:];nc=max(1,round(.3*len(train)));fit=train[:-nc];cal=train[-nc:]
    X,Y=flatten(U,fit);sc=StandardScaler().fit(X);m=Ridge(alpha=10).fit(sc.transform(X),Y)
    cp=predict(m,sc,U,cal);tp=predict(m,sc,U,test);cs=np.sort([np.min(v[0]) for v in cp.values()]);rank=min(math.ceil(.95*(len(cs)+1)),len(cs));g=float(cs[rank-1])
    ev={i:cell_events(p,g) for i,p in tp.items()};splits.append(ev);rs.append(exact(list(ev.values())))
   ev=[v for q in splits for v in q.values()];w=[1/(5*len(q)) for q in splits for v in q.values()];r=exact(ev,w)
   prob,ci=bootstrap(splits,ids,seed=4321);R.append(dict(endpoint=90,variant=variant,source=s,target=t,bootstrap_feasible=prob,split_infeasible=sum(q['classification']=='infeasible' for q in rs),**r))
   print(variant,s,t,'target-fit',r['classification'],round(r['D'],3),flush=True)
 pd.DataFrame(R).to_csv(out/'target_fit_control.csv',index=False)
