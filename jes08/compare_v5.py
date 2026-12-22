"""Recreate the historical comparison using the transcribed V5 table; no new historical results."""
import pandas as pd
v=pd.read_csv('historical_v5/manuscript_table_03.csv')
pairs=v.iloc[:,0].str.split(' → ',expand=True)
v=pd.DataFrame({'source':pairs[0],'target':pairs[1],'V5':v.iloc[:,1]})
x=pd.read_csv('jes08/results/cnn_directions.csv')
x=x[x.method=='source_only'].merge(v,on=['source','target'])
x['same_feasibility']=(x.V5=='I')==(~x.feasible)
x[['source','target','V5','classification','same_feasibility','D','bootstrap_feasible']].to_csv('jes08/results/v5_cnn_comparison.csv',index=False)
print('Feasibility agreement:',x.same_feasibility.sum(),len(x))
