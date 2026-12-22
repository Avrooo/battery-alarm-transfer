"""Validate archived outputs without model training or loading pickles."""
from pathlib import Path
import pandas as pd
from collections import Counter
import subprocess,sys
root=Path(__file__).resolve().parent
v=pd.read_csv(root/'historical_v5/manuscript_table_03.csv')
assert Counter(v.iloc[:,1])=={'I':16,'R':3,'T':1}
v=pd.read_csv(root/'historical_v5/manuscript_table_04.csv')
assert Counter(v.iloc[:,1])=={'I':8,'R':1,'T':1}
s=pd.read_csv(root/'jes07/results/split_results.csv')
assert len(s)==260
subprocess.run([sys.executable,'jes08/verify_results.py'],cwd=root,check=True)
print('PASS: historical transcription (20+10 directions), JES07 260 splits, JES08 archived output integrity checks.')
