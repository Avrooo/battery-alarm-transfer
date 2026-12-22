"""Independent V5-style neural sensitivity; reconstructed architecture, not exact replay.
30 source-only fits (5 repeats, 6 source fleets), and fixed-strength split-0 Shandong MMD/CORAL/DANN pilots.
"""
import sys,pathlib, math, os, multiprocessing as mp
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
root=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root/'jes07'))
import run_transfer as rt
torch.set_num_threads(1);torch.set_num_interop_threads(1)
D={}
for f,ds in rt.data.items():
 D[f]={}
 for i,(x,y,c,p) in ds.items():
  hit=np.flatnonzero(y<=.90)
  if not len(hit) or c[hit[0]]<40:continue
  L=c[hit[0]];ix=c<L;x=x[ix].copy();y=y[ix];c=c[ix]
  x[~np.isfinite(x).all(axis=1)]=np.nan;x=pd.DataFrame(x).ffill().to_numpy()
  if len(x)<10 or not np.isfinite(x).all():continue
  q=np.column_stack([x,x-np.median(x[:10],axis=0)]).astype('float32')
  m=c>=15
  D[f][i]=(q,y.astype('float32'),c,L,p)
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Conv1d(32,16,3,padding=1),nn.ReLU(),nn.Conv1d(16,16,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(16,64),nn.ReLU())
  self.head=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1));self.domain=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))
 def forward(self,x):
  z=self.enc(x);return self.head(z).squeeze(-1)+.95,z
class GRL(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x):return x.view_as(x)
 @staticmethod
 def backward(ctx,grad):return -grad
def align_loss(method,net,s,t):
 if method=='coral':
  s=s-s.mean(0);t=t-t.mean(0);cs=s.T@s/(len(s)-1);ct=t.T@t/(len(t)-1)
  return ((cs-ct)**2).mean()/4
 if method=='mmd':
  def k(a,b):
   d=torch.cdist(a,b).square();return sum(torch.exp(-d/(2*w)) for w in [.25,1.,4.])/3
  return k(s,s).mean()+k(t,t).mean()-2*k(s,t).mean()
 if method=='dann':
  x=torch.cat([s,t]);lab=torch.cat([torch.zeros(len(s),dtype=torch.long),torch.ones(len(t),dtype=torch.long)])
  return F.cross_entropy(net.domain(GRL.apply(x)),lab)
 raise ValueError(method)
def windows(q,sc):
 q=sc.transform(q).astype('float32')
 arr=np.lib.stride_tricks.sliding_window_view(np.pad(q,((19,0),(0,0)),mode='edge'),20,axis=0).copy()
 return torch.from_numpy(arr)
def batch(S,ids,sc):
 x=[];y=[]
 for i in ids:
  q,Y,c,L,p=S[i];m=c>=15;x.append(windows(q,sc)[m]);y.append(torch.from_numpy(Y[m]))
 return torch.cat(x),torch.cat(y)
def split_source(f,rep):
 a=np.random.default_rng(20261221+rep).permutation(sorted(D[f]));n=round(.2*len(a));return a[:-2*n],a[-2*n:-n],a[-n:]
def split_target(s,t,rep):
 rng=np.random.default_rng(20261221+rep);rng.permutation(sorted(D[s]));b=rng.permutation(sorted(D[t]));return b[:len(b)//2],b[len(b)//2:]
def predict(net,sc,ds,ids):
 o={}
 net.eval()
 with torch.no_grad():
  for i in ids:
   q,y,c,L,p=ds[i];m=c>=15;xx=windows(q,sc)[m];pred=torch.cat([net(z)[0] for z in xx.split(512)]).numpy()
   smooth=pd.Series(pred).rolling(5,min_periods=1).mean().to_numpy();o[i]=(smooth,c[m],L,p,float(np.mean((pred-y[m])**2)))
 return o
def job(args):
 s,rep,t,method=args;S=D[s];fit,sel,cal=split_source(s,rep)
 seed=20261221+rep;torch.manual_seed(seed);rng=np.random.default_rng(seed)
 sc=StandardScaler().fit(np.concatenate([S[i][0] for i in fit]));X,Y=batch(S,fit,sc);V,Yv=batch(S,sel,sc)
 if method!='source_only':
  unl,test=split_target(s,t,rep);U,_=batch(D[t],unl,sc)
 net=Net();opt=torch.optim.Adam(net.parameters(),lr=.001);best=None
 for step in range(1,1501):
  ix=rng.integers(len(Y),size=32);pred,z=net(X[ix]);loss=F.mse_loss(pred,Y[ix])
  if method!='source_only':
   jx=rng.integers(len(U),size=32);_,zt=net(U[jx]);loss=loss+.1*align_loss(method,net,z,zt)
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
  if step%500==0:
   with torch.no_grad():
    val=torch.cat([net(v)[0] for v in V.split(512)]);err=F.mse_loss(val,Yv).item()
   if np.isfinite(err) and (best is None or err<best[0]):best=(err,step,{k:v.detach().clone() for k,v in net.state_dict().items()})
 if best is None:raise RuntimeError(f'nonfinite {args}')
 net.load_state_dict(best[2]);cp=predict(net,sc,S,cal);cs=np.sort([np.min(x[0]) for x in cp.values()]);g=cs[min(math.ceil(.95*(len(cs)+1)),len(cs))-1]
 oo=[]
 for target in (list(D) if method=='source_only' else [t]):
  if target==s:continue
  un,test=split_target(s,target,rep);tp=predict(net,sc,D[target],test);ev={i:rt.cell_events(p,g) for i,p in tp.items()}
  r=rt.exact(list(ev.values()));oo.append((dict(source=s,target=target,split=rep,method=method,selected_step=best[1],source_val_rmse=np.sqrt(best[0]),rmse=np.sqrt(np.mean([p[-1] for p in tp.values()])),source_level=g,**r),ev))
 return oo
def main():
 full='--full-align' in sys.argv
 jobs=[] if full else [(s,r,None,'source_only') for s in sorted(D) for r in range(5)]
 # Pilot fixed 0.1 alignment weight; split-0 only, selected on source validation.
 jobs += [(s,r,t,m) for s in sorted(D) for t in sorted(D) if s!=t and 'Shandong' in (s,t) for m in ['mmd','coral','dann'] for r in (range(5) if full else [0])]
 results=[];all_ev={}
 with mp.get_context('fork').Pool(5) as pool:
  for count,oo in enumerate(pool.imap_unordered(job,jobs),1):
   for row,ev in oo:
    results.append(row);all_ev[row['source'],row['target'],row['method'],row['split']]=ev
   pd.DataFrame(results).to_csv(out/'cnn_splits.csv',index=False)
   print('neural complete',count,'/',len(jobs),oo[0][0]['method'],oo[0][0]['source'],oo[0][0]['split'],flush=True)
 import pickle
 with open(out/'cnn_events.pkl','wb') as f:pickle.dump(all_ev,f)
 d=pd.DataFrame(results);summary=[]
 for (s,t,method),g in d.groupby(['source','target','method']):
  ls=[all_ev[s,t,method,r] for r in sorted(g.split)];n=len(ls)
  r=rt.exact([v for q in ls for v in q.values()],[1/(n*len(q)) for q in ls for v in q.values()])
  tids=sorted(D[t]);p,_=rt.bootstrap(ls,tids,seed=4321)
  summary.append(dict(source=s,target=t,method=method,splits=n,rmse=g.rmse.median(),bootstrap_feasible=p,split_infeasible=(g.D>1+1e-9).sum(),**r))
 pd.DataFrame(summary).to_csv(out/'cnn_directions.csv',index=False)
if __name__=='__main__':main()
