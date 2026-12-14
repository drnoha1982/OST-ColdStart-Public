from pathlib import Path
import numpy as np,pandas as pd
from tie_aware_metrics import expected_metrics
p=Path(__file__).parent; rec=[]
for seed in range(5):
 a=np.load(p/f'frozen_scores_seed{seed}.npz')
 for d,y,s in zip(a['disease_indices'],a['labels'],a['scores']):
  rec.append({'seed':seed,'disease_index':d,'positive_count':int(y.sum()),**expected_metrics(y,s)})
df=pd.DataFrame(rec);df.to_csv(p/'tie_aware_frozen_per_disease.csv',index=False)
cols=['mrr','average_precision','hits@10','recall@10','ndcg@10','auroc']; agg=df.groupby('seed')[cols].mean();agg.to_csv(p/'tie_aware_frozen_per_seed.csv');print(agg.to_string()); print('mean',agg.mean().to_dict());print('single indication n',len(df[df.positive_count==1]),'max MRR-AP',abs(df.loc[df.positive_count==1,'mrr']-df.loc[df.positive_count==1,'average_precision']).max());print(df[df.positive_count==1][cols].mean().to_string())
assert len(df)==1342
assert np.allclose(df.loc[df.positive_count==1,'mrr'],df.loc[df.positive_count==1,'average_precision'])
c=pd.read_csv(p/'coverage_by_disease.csv'); j=df.merge(c,on=['seed','disease_index','positive_count'],validate='one_to_one'); j['similarity_bin']=pd.cut(j.max_similarity_raw.clip(0,1),[-np.inf,.05,.1,.2,.5,.95,1],labels=['<=.05','.05-.10','.10-.20','.20-.50','.50-.95','>.95']); tab=j.groupby('similarity_bin',observed=False)[cols].agg('mean');tab.insert(0,'n',j.groupby('similarity_bin',observed=False).size());tab.to_csv(p/'corrected_similarity_bins_frozen.csv');print(tab.to_string())
