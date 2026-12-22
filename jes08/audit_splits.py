import sys,pathlib,collections,numpy as np,pandas as pd
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);sys.path.insert(0,str(root/'jes07'));import run_transfer as rt
D,_=rt.get_cells(90,'all16');rows=[];checks=[]
for s,S in sorted(D.items()):
 for t,U in sorted(D.items()):
  if s==t:continue
  for rep in range(5):
   rng=np.random.default_rng(20261221+rep);a=rng.permutation(sorted(S));b=rng.permutation(sorted(U));n=round(.2*len(a));sf,sv,sc=a[:-2*n],a[-2*n:-n],a[-n:];un,test=b[:len(b)//2],b[len(b)//2:];nc=max(1,round(.3*len(un)));tf,tc=un[:-nc],un[-nc:]
   roles={'source_fit':sf,'source_selection':sv,'source_calibration':sc,'target_unscored':un,'target_scored':test,'target_reference_fit':tf,'target_reference_calibration':tc}
   assert set(sf).isdisjoint(sv) and set(sf).isdisjoint(sc) and set(sv).isdisjoint(sc)
   assert set(un).isdisjoint(test) and set(tf).isdisjoint(tc) and set(tf).isdisjoint(test) and set(tc).isdisjoint(test)
   assert set(sf)|set(sv)|set(sc)==set(S) and set(un)|set(test)==set(U) and set(tf)|set(tc)==set(un)
   for role,ids in roles.items():
    rows += [dict(source=s,target=t,split=rep,role=role,cell=i) for i in ids]
   checks.append([s,t,rep,True,len(sf),len(sv),len(sc),len(un),len(test)])
pd.DataFrame(rows).to_csv(out/'split_membership.csv.gz',index=False)
pd.DataFrame(checks,columns=['source','target','split','passed','source_fit','source_select','source_cal','target_unscored','target_scored']).to_csv(out/'split_audit.csv',index=False)
print('split audits',len(checks),'pass')
