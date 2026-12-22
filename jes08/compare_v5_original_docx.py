from docx import Document
import pandas as pd
d=Document('upload/Battery fleet transfer manuscript v5 JES.docx');v=[]
for row in d.tables[2].rows[1:]:
 s,t=row.cells[0].text.split(' → ');v.append([s,t,row.cells[1].text])
x=pd.read_csv('jes08/results/cnn_directions.csv');x=x[x.method=='source_only'].merge(pd.DataFrame(v,columns=['source','target','V5']),on=['source','target'])
x['same_feasibility']=(x.V5=='I')==(~x.feasible)
x[['source','target','V5','classification','same_feasibility','D','bootstrap_feasible']].to_csv('jes08/results/v5_cnn_comparison.csv',index=False)
print('Feasibility agreement:',x.same_feasibility.sum(),len(x))
