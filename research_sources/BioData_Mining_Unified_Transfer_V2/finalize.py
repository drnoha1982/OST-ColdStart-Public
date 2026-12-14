from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from tie_aware_metrics import expected_metrics
from run_transfer import METRICS
root=Path(__file__).parent; out=root/'results'; rows=[]; checks=[]; all_d=[]
cache=out/'cache_d14f210e84df'; D=np.load(cache/'disease_indices.npy'); R=np.load(cache/'drug_indices.npy'); Y=sparse.load_npz(cache/'indications.npz'); lookup={d:i for i,d in enumerate(D)}
for seed in range(5):
 split=pd.read_csv(root/'splits'/f'disease_splits_seed{seed}.csv'); test=split[split.split=='test'].sort_values('disease_index'); g=pd.read_csv(out/f'validation_grid_seed{seed}.csv'); assert len(g)==40
 for model in ['OST','TFIDF','Popularity']:
  df=pd.read_csv(out/f'{model}_seed{seed}_per_disease.csv'); z=np.load(out/f'{model}_seed{seed}_scores.npz'); ids=z['disease_ids']; scores=z['scores']; labels=z['labels']; assert scores.shape==(len(test),7957) and np.isfinite(scores).all(); assert np.array_equal(ids,test.disease_index) and np.array_equal(ids,df.disease_index) and np.array_equal(R,z['drug_ids']); assert np.array_equal(labels,Y[[lookup[d] for d in ids]].toarray()); assert np.array_equal(df.split_group,test.split_group); assert np.array_equal(df.positive_nonzero,((labels==1)&(scores>0)).sum(1)); assert np.array_equal(df.all_zero,(scores==0).all(1)); assert np.allclose(df.loc[df.positive_count==1,'mrr'],df.loc[df.positive_count==1,'average_precision']);
  replay=pd.DataFrame([expected_metrics(y,s) for y,s in zip(labels,scores)]); err=float(np.max(np.abs(replay[METRICS].values-df[METRICS].values))); assert err<1e-10
  b=g.iloc[0] if model=='OST' else g[g.strength==0].iloc[0] if model=='TFIDF' else None; cfg={} if b is None else {k:b[k] for k in ['strength','k','power']}; rows.append(dict(seed=seed,model=model,**cfg,**df[METRICS].mean().to_dict())); checks.append(dict(seed=seed,model=model,test_diseases=len(df),positive_labels=int(labels.sum()),max_metric_replay_error=err)); all_d.append(df.assign(seed=seed,model=model))
summary=pd.DataFrame(rows); summary.to_csv(out/'per_seed.csv',index=False); summary.groupby('model')[METRICS].agg(['mean','std']).to_csv(out/'aggregate.csv'); pd.DataFrame(checks).to_csv(out/'verification.csv',index=False); full=pd.concat(all_d); full.to_csv(out/'all_per_disease.csv',index=False); print(summary.to_string(index=False)); print(summary.groupby('model')[METRICS].agg(['mean','std']).round(6).to_string()); print(full.groupby('model')[['positive_count','positive_nonzero','all_zero']].sum()); print('Verified all 15 score matrices')
