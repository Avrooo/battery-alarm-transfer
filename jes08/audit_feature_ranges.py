import sys,pathlib,pandas as pd,numpy as np,zipfile,hashlib,json
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);z=zipfile.ZipFile(root/'jes06/original_source/PINN4SOH-v1.zip');a=[]
cols=['Vmean','Vstd','Vkurt','Vskew','CCQ','CCtime','Vslope','Ventropy','Imean','Istd','Ikurt','Iskew','CVQ','CVtime','Islope','Ientropy']
for n in z.namelist():
 if '/data/' not in n or not n.endswith('.csv'):continue
 p=n.split('/');f={'HUST data':'HUST','MIT data':'MIT','XJTU data':'XJTU'}.get(p[2])
 if p[2]=='TJU data':f={'Dataset_1_NCA_battery':'TJU-NCA','Dataset_2_NCM_battery':'TJU-NCM'}.get(p[3])
 if f:
  d=pd.read_csv(z.open(n));a.append([f,n,*np.median(d.iloc[:10,:16],axis=0)])
f=pd.read_csv(root/'jes07/shandong_proxy.csv.gz')
for i,g in f.groupby('battery'):a.append(['Shandong',i,*np.median(g.sort_values('cycle').iloc[:10,3:],axis=0)])
d=pd.DataFrame(a,columns=['fleet','cell']+cols); d.to_csv(out/'initial_feature_audit.csv',index=False)
d.groupby('fleet')[cols].median().to_csv(out/'initial_feature_medians.csv')
idx=json.load(open(root/'jes07/preprocess_index.json')); rows=[]
for p in (root/'jes08/upstream').glob('*'):
 x=next((x for x in idx if x['name']==p.name),None)
 if x:rows.append([p.name,x['sha'],hashlib.sha256(p.read_bytes()).hexdigest(),x['html_url']])
if rows:pd.DataFrame(rows,columns=['name','github_blob_sha','sha256','url']).to_csv(out/'upstream_provenance.csv',index=False)
