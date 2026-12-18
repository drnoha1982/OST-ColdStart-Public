"""Exploratory KRR contrast, separate six-metric Holm family; same 423 clusters."""
import argparse,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
p=argparse.ArgumentParser();p.add_argument('--krr',type=Path,required=True);p.add_argument('--ost',type=Path,required=True);p.add_argument('--groups',type=Path);p.add_argument('--cache',type=Path);a=p.parse_args();assert a.groups or a.cache
M=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']; lst=[]
for s in range(5):
 x=pd.read_csv(a.krr/f'per_disease_seed{s}.csv').set_index('disease_index').sort_index();y=pd.read_csv(a.ost/f'OST_seed{s}_per_disease.csv').set_index('disease_index').sort_index()
 assert x.index.equals(y.index) and x.positive_count.equals(y.positive_count)
 with np.load(a.krr/f'scores_seed{s}.npz') as q,np.load(a.ost/f'OST_seed{s}_scores.npz') as r:
  assert all(np.array_equal(q[k],r[k]) for k in ['labels','drug_ids','disease_ids'])
 lst.append((y[M]-x[M]).reset_index())
u=pd.concat(lst).groupby('disease_index')[M].mean()
if a.cache:
 Y=sparse.load_npz(a.cache/'indications.npz').astype(np.int32); ids=np.load(a.cache/'disease_indices.npy'); k=np.asarray(Y.sum(1)).ravel(); keep=k>0; Y=Y[keep]; ids=ids[keep]; k=k[keep]; I=(Y@Y.T).toarray(); J=I/(k[:,None]+k[None,:]-I); n,g=connected_components(sparse.csr_matrix(J>=.6),directed=False); assert n==610
 c=pd.Series(g,index=ids).loc[u.index].to_numpy()
 if a.groups:
  with zipfile.ZipFile(a.groups) as z: old=pd.read_csv(z.open('leakage_sensitivity_v3/groups_0.60.csv')).set_index('disease_index').split_group.loc[u.index].to_numpy()
  assert np.array_equal(c,old)
else:
 with zipfile.ZipFile(a.groups) as z: c=pd.read_csv(z.open('leakage_sensitivity_v3/groups_0.60.csv')).set_index('disease_index').split_group.loc[u.index].to_numpy()
assert len(u)==898 and len(set(c))==423
sums=u.groupby(c).sum().to_numpy(); counts=pd.Series(c).value_counts().sort_index().to_numpy(); k=len(counts); rng=np.random.default_rng(20261212); N=10000; obs=sums.sum(0)/counts.sum(); w=rng.multinomial(k,np.ones(k)/k,size=N); boot=(w@sums)/(w@counts)[:,None]; null=rng.choice([-1,1],size=(N,k))@sums/counts.sum(); p=(1+(np.abs(null)>=np.abs(obs)).sum(0))/(N+1); order=np.argsort(p); adj=np.empty(len(p)); adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))); lo,hi=np.quantile(boot,[.025,.975],axis=0)
r=pd.DataFrame(dict(metric=M,OST_minus_KRR=obs,ci_low=lo,ci_high=hi,p_raw=p,p_holm_6=adj));r.to_csv(a.krr/'paired_clusters.csv',index=False);print(r.to_string(index=False))
