from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
m=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
p=pd.read_csv(R/'phase1_verified/per_seed.csv')
s=pd.read_csv(R/'phase1_verified/summary.csv').set_index('Model').sort_index()
a=pd.read_csv(R/'output/score_audit.csv')
assert len(p)==len(a)==40 and p.Model.nunique()==8 and set(p.Seed)==set(range(5))
assert not p.duplicated(['Model','Seed']).any() and a.records.sum()==10736
q=p.merge(a,on=['Model','Seed'],suffixes=('_ref','_audit'),validate='one_to_one')
for k in m: np.testing.assert_allclose(q[k+'_ref'],q[k+'_audit'],rtol=0,atol=1e-9)
np.testing.assert_allclose(p.groupby('Model')[m].mean().sort_index(),s[m],rtol=0,atol=1e-9)
print('PASS: 40 stored aggregate rows, 8 models, 5 seeds, 6 metrics; aggregate consistency only')
