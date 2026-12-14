from pathlib import Path
import numpy as np,pandas as pd
from run_transfer import METRICS
p=Path(__file__).parent/'results'; d=pd.read_csv(p/'all_per_disease.csv'); idx=['seed','disease_index','split_group','positive_count']; assert d.groupby('disease_index').split_group.nunique().max()==1
out=[]; strat=[]; B=10000
for comp in ['TFIDF','Popularity']:
 a=d[d.model=='OST'].set_index(idx)[METRICS]; b=d[d.model==comp].set_index(idx)[METRICS]; assert a.index.equals(b.index); diff=(a-b).reset_index(); groups=sorted(diff.split_group.unique()); n=len(groups); sizes=np.zeros((n,5)); sums=np.zeros((n,5,len(METRICS))); gidx={g:i for i,g in enumerate(groups)}
 for (g,s),z in diff.groupby(['split_group','seed']):
  sizes[gidx[g],s]=len(z); sums[gidx[g],s]=z[METRICS].sum().values
 den=sizes.sum(0); contrib=(sums/den[None,:,None]).mean(1); obs=contrib.sum(0); rng=np.random.default_rng(20261125); boots=[]; perm=[]
 for _ in range(B//200):
  w=rng.multinomial(n,np.full(n,1/n),size=200); dd=w@sizes; nn=(w@sums.reshape(n,-1)).reshape(-1,5,len(METRICS)); boots.append((nn/dd[:,:,None]).mean(1)); perm.append(rng.choice([-1,1],size=(200,n))@contrib)
 boot=np.concatenate(boots); null=np.concatenate(perm); assert np.isfinite(boot).all(); pv=(1+(np.abs(null)>=np.abs(obs)).sum(0))/(B+1); order=np.argsort(pv); adj=np.empty_like(pv); adj[order]=np.minimum(1,np.maximum.accumulate(pv[order]*(len(pv)-np.arange(len(pv)))))
 for j,m in enumerate(METRICS): out.append(dict(comparator=comp,metric=m,difference=obs[j],ci_low=np.quantile(boot[:,j],.025),ci_high=np.quantile(boot[:,j],.975),p_signflip=pv[j],p_holm_within_comparator=adj[j],clusters=n,replicates=B))
 diff['indication_bin']=pd.cut(diff.positive_count,[0,1,3,10,np.inf],labels=['1','2-3','4-10','11+']);
 for k,z in diff.groupby('indication_bin',observed=True): strat.append(dict(comparator=comp,indication_bin=k,n=len(z),**z[METRICS].mean().to_dict()))
pd.DataFrame(out).to_csv(p/'paired_cluster_comparisons.csv',index=False); pd.DataFrame(strat).to_csv(p/'paired_indication_strata.csv',index=False); print(pd.DataFrame(out).to_string(index=False)); print(pd.DataFrame(strat).to_string(index=False))
