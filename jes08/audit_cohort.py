import zipfile,pathlib,numpy as np,pandas as pd,sys
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);a=[];z=zipfile.ZipFile(root/'jes06/original_source/PINN4SOH-v1.zip')
for n in z.namelist():
 if '/data/' not in n or not n.endswith('.csv'):continue
 p=n.split('/');f={'HUST data':'HUST','MIT data':'MIT','XJTU data':'XJTU'}.get(p[2])
 if p[2]=='TJU data':f={'Dataset_1_NCA_battery':'TJU-NCA','Dataset_2_NCM_battery':'TJU-NCM'}.get(p[3])
 if not f:continue
 d=pd.read_csv(z.open(n));q=d.capacity.to_numpy();smooth=pd.Series(q).rolling(5,center=True,min_periods=1).median().to_numpy()
 for method,b in [('first_raw',q[0]),('first_smoothed',smooth[0]),('first5_median',np.median(q[:5])),('first10_median',np.median(q[:10]))]:
  for ep in [90,85,80]:
   h=np.flatnonzero(smooth/b<=ep/100);L=h[0]+1 if len(h) else 0;a.append([f,n,method,ep,L,L>=40])
d=pd.DataFrame(a,columns=['fleet','cell','normalization','endpoint','first_hit','eligible']);d.to_csv(out/'capacity_normalization_cells.csv',index=False)
g=d.groupby(['fleet','normalization','endpoint']).eligible.sum().unstack();g.to_csv(out/'capacity_normalization_counts.csv');print(g)
