import zipfile,io,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
z=zipfile.ZipFile(sys.argv[1]); o=Path(sys.argv[2]);o.mkdir(exist_ok=True,parents=True)
assert z.testzip() is None
read=lambda f:pd.read_csv(z.open(f))
sha=lambda b:hashlib.sha256(b).hexdigest()
m=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']; d=read('unified_benchmark_extended.csv');g=read('statistical_groups/groups_0.60.csv'); a=[]; diagnostics=[]; configs=[]
for model in ['DistMult','ComplEx']:
 for seed in range(5):
  p=f'final/{model}/seed{seed}/'; r=json.loads(z.read(p+'COMPLETED.json'));configs.append(r['config']);assert r['config']['script']==sha(z.read('E12_train.py'))
  for f,h in r['hashes'].items():assert sha(z.read(p+f))==h
  assert sha(z.read(f'splits/disease_splits_seed{seed}.csv'))==r['config']['splits'][seed]
  s=read(f'splits/disease_splits_seed{seed}.csv').query("split=='test'").set_index('disease_index'); t=read(p+'per_disease.csv').set_index('disease_index');assert set(s.index)==set(t.index);assert (s.indication_count==t.positive_count.reindex(s.index)).all()
  gr=read(p+'validation_grid.csv');assert len(gr)==40; best=gr.sort_values(['ndcg@10','average_precision','mrr'],ascending=False).iloc[0]; assert (best.dimension,best.lr,best.epoch)==(r['selected']['dimension'],r['selected']['lr'],r['selected']['epoch'])
  with np.load(io.BytesIO(z.read(p+'scores.npz'))) as n:
   sc=n['scores']; y=n['labels']; ids=n['disease_ids']; drugs=n['drug_ids'];assert sc.shape==y.shape==(len(t),7957);assert len(set(drugs))==7957;assert set(ids)==set(t.index);assert np.isfinite(sc).all() and np.isin(y,[0,1]).all(); P=y.sum(1);assert np.array_equal(P,t.loc[ids].positive_count)
   ranks=rankdata(sc,axis=1);auc=((ranks*y).sum(1)-P*(P+1)/2)/(P*(7957-P));assert np.allclose(auc,t.loc[ids].auroc,atol=1e-10)
   diagnostics.append(dict(model=model,seed=seed,auc=auc.mean(),positive_mean=(sc*y).sum()/y.sum(),unlabeled_mean=(sc*(1-y)).sum()/(1-y).sum(),selected_epoch=int(best.epoch),validation_ndcg=best['ndcg@10']))
  sub=d[(d.Model==model)&(d.Seed==seed)].set_index('disease_index');assert np.allclose(sub.loc[t.index,m],t[m]);a.append((model,seed,len(t)))
assert all(c==configs[0] for c in configs);assert len(d)==9394 and not d.duplicated(['Model','Seed','disease_index']).any(); assert np.isfinite(d[m]).all().all(); assert d.groupby(['Seed','disease_index']).Model.nunique().eq(7).all()
seed=d.groupby(['Model','Seed'])[m].mean();summary=seed.groupby('Model').agg(['mean','std']);summary.to_csv(o/'verified_summary.csv');pd.DataFrame(diagnostics).to_csv(o/'training_diagnostics.csv',index=False)
# Average within repeated diseases, then resample stable therapeutic clusters, preserving disease weighting.
rng=np.random.default_rng(20261207); out=[]
for comp in sorted(set(d.Model)-{'OST'}):
 p=d.pivot(index=['Seed','disease_index'],columns='Model',values=m);delta=(p.xs('OST',axis=1,level=1)-p.xs(comp,axis=1,level=1)).groupby('disease_index').mean().reset_index().merge(g[['disease_index','split_group']],validate='one_to_one');assert len(delta)==p.index.get_level_values('disease_index').nunique()
 sums=delta.groupby('split_group')[m].sum().to_numpy(); sizes=delta.groupby('split_group').size().to_numpy(); C=len(sizes); N=sum(sizes); obs=sums.sum(0)/N; bs=[]; perm=[]
 for _ in range(20):
  ix=rng.integers(C,size=(500,C));bs.append(sums[ix].sum(1)/sizes[ix].sum(1)[:,None]);sign=rng.choice([-1,1],size=(500,C));perm.append(sign@sums/N)
 b=np.concatenate(bs);q=np.concatenate(perm);lo,hi=np.quantile(b,[.025,.975],axis=0);pv=(1+(abs(q)>=abs(obs)).sum(0))/10001
 for j,k in enumerate(m):out.append(dict(comparator=comp,metric=k,diseases=N,clusters=C,mean_difference=obs[j],ci_low=lo[j],ci_high=hi[j],p=pv[j],paired_dz=obs[j]/delta[k].std(ddof=1)))
r=pd.DataFrame(out);r['p_holm']=multipletests(r.p,method='holm')[1];r.to_csv(o/'paired_cluster_statistics.csv',index=False)
print(summary.round(5));print(pd.DataFrame(diagnostics).to_string(index=False));print(r[r.metric=='ndcg@10'].to_string(index=False));print('significant',sum(r.p_holm<.05),'of',len(r));print('verified',a)
