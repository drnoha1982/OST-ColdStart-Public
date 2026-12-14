import numpy as np,pandas as pd,zipfile,hashlib,json,io
from pathlib import Path
D=Path(__file__).parent
P=zipfile.ZipFile(D/'E15_TxGNN_OST_Paired_Analysis.zip'); F=zipfile.ZipFile(D/'E15_Final_Results.zip'); L=zipfile.ZipFile(D/'Leakage_Sensitivity_Analysis_V3.zip')
assert P.testzip() is None
p=pd.read_csv(P.open('E15_TxGNN_vs_OST_paired_per_disease.csv'))
metrics=['mrr','average_precision','hits@10','recall@10','ndcg@10','auroc']
for s,n in enumerate([258,332,271,250,231]):
 base=f'finetune_cpu_v1/seed{s}/'; meta=json.loads(F.read(base+'COMPLETED.json')); q=p[p.seed==s].set_index('disease_index'); r=pd.read_csv(F.open(base+'per_disease.csv')).set_index('disease_index')
 assert len(q)==n and q.index.is_unique and set(q.index)==set(r.index)
 for name,h in meta['hashes'].items():
  b=P.read(f'best_models/seed{s}/best.pt') if name=='best.pt' else F.read(base+name)
  assert hashlib.sha256(b).hexdigest()==h
 for m in metrics: np.testing.assert_allclose(q[f'TxGNN_{m}'],r.loc[q.index,m],atol=1e-9)
 print('verified seed',s,'best epoch',meta['best_epoch'])
g=pd.read_csv(L.open('leakage_sensitivity_v3/groups_0.60.csv')).rename(columns={'split_group':'cluster'})
p=p.merge(g[['disease_index','cluster']],on='disease_index',validate='many_to_one'); assert len(p)==1342
for m in metrics:p['diff_'+m]=p['OST_'+m]-p['TxGNN_'+m]
u=p.groupby(['disease_index','cluster'])[ ['diff_'+m for m in metrics]].mean().reset_index(); assert len(u)==898
print('unique diseases',len(u),'clusters',u.cluster.nunique())
rng=np.random.default_rng(20261212); B=10000; c=u.groupby('cluster'); sums=c[['diff_'+m for m in metrics]].sum().to_numpy(); counts=c.size().to_numpy(); k=len(counts); obs=sums.sum(0)/counts.sum(); w=rng.multinomial(k,np.ones(k)/k,size=B); boot=(w@sums)/(w@counts)[:,None]; flips=rng.choice([-1,1],size=(B,k)); null=flips@sums/counts.sum(); pv=(1+(np.abs(null)>=np.abs(obs)).sum(0))/(B+1); order=np.argsort(pv); adj=np.empty(6); adj[order]=np.minimum(1,np.maximum.accumulate(pv[order]*np.arange(6,0,-1))); lo,hi=np.quantile(boot,[.025,.975],axis=0)
out=pd.DataFrame(dict(metric=metrics,mean_difference=obs,ci_low=lo,ci_high=hi,p_raw=pv,p_holm=adj,diseases=len(u),clusters=k)); print(out.to_string(index=False)); out.to_csv(D/'E15_final_paired_statistics.csv',index=False)
