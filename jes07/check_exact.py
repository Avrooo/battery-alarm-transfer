import sys
# run_transfer imports prepared dataset from given root; set args for import.
from run_transfer import exact,cell_events
import numpy as np
rng=np.random.default_rng(47)
for j in range(200):
 paths=[];events=[]
 for i in range(rng.integers(2,20)):
  t=np.arange(15,rng.integers(30,80)); L=t[-1]+1; p=np.round(rng.normal(.9,.1,len(t)),2)
  paths.append((p,t,L));events.append(cell_events((p,t,L,'',0),0))
 levels=np.r_[-np.inf,np.unique(np.concatenate([p for p,t,L in paths]))]
 R=[];W=[]
 for g in levels:
  risk=waste=0
  for p,t,L in paths:
   hit=t[p<=g]
   if len(hit):waste+=1-hit[0]/L
   else:risk+=1
  R.append(risk/len(paths));W.append(waste/len(paths))
 r=exact(events);d=min(np.maximum(np.array(R)/.07,np.array(W)/.5))
 assert abs(r['D']-d)<1e-9,(j,r,d)
 assert r['feasible']==bool(np.any((np.array(R)<=.07)&(np.array(W)<=.5)))
print('200 randomized tied-score event sweeps matched brute force (severity and feasibility).')
