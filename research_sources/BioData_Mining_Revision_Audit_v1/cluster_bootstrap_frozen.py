"""Cluster bootstrap on archived fixed-configuration replay, conditional on five observed splits.
Sample a shared treatment-profile group once per replicate, preserving all its seed observations.
Each replicate computes within-seed disease macro means, then equally averages five seed means.
"""
from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).parent
m=pd.read_csv(p/'tie_aware_frozen_per_disease.csv'); c=pd.read_csv(p/'coverage_by_disease.csv'); d=m.merge(c[['seed','disease_index','split_group']],on=['seed','disease_index'],validate='one_to_one'); assert d.groupby('disease_index').split_group.nunique().max()==1
metrics=['mrr','average_precision','hits@10','recall@10','ndcg@10','auroc']; g=pd.Index(sorted(d.split_group.unique())); n=len(g); sizes=np.zeros((n,5)); vals=np.zeros((n,5,len(metrics)))
for (group,seed),z in d.groupby(['split_group','seed']):
 i=g.get_loc(group); sizes[i,seed]=len(z); vals[i,seed]=z[metrics].sum().to_numpy()
rng=np.random.default_rng(20261125); boots=[]
for start in range(0,10000,200):
 w=rng.multinomial(n,np.full(n,1/n),size=200); den=w@sizes; num=(w@vals.reshape(n,-1)).reshape(-1,5,len(metrics)); boots.append((num/den[:,:,None]).mean(axis=1))
b=np.concatenate(boots); assert np.isfinite(b).all(); a=d.groupby('seed')[metrics].mean().mean(); out=pd.DataFrame({'metric':metrics,'estimate':a.to_numpy(),'ci_low':np.quantile(b,.025,axis=0),'ci_high':np.quantile(b,.975,axis=0),'clusters':n,'bootstrap_replicates':10000});out.to_csv(p/'cluster_bootstrap_frozen.csv',index=False);print(out.to_string(index=False));print('unique diseases',d.disease_index.nunique())
# Descriptive indication-size stratification, not independence-based inference.
d['indication_bin']=pd.cut(d.positive_count,[0,1,3,10,np.inf],labels=['1','2-3','4-10','11+']); t=d.groupby('indication_bin',observed=False)[metrics].mean(); t.insert(0,'n',d.groupby('indication_bin',observed=False).size());t.to_csv(p/'indication_size_stratification_frozen.csv');print(t.to_string())
