import zipfile,io,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests
root=Path('/mnt/data');o=root/'E12B_Analysis';o.mkdir(exist_ok=True)
z=zipfile.ZipFile(root/'E12B_Final_Results.zip');a=zipfile.ZipFile(root/'E12_Complete_Results_V5.zip');u=zipfile.ZipFile(root/'BioData_Mining_Unified_Transfer_V2.zip');sha=lambda b:hashlib.sha256(b).hexdigest();read=lambda z,n:pd.read_csv(z.open(n));m=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc'];old=read(a,'unified_benchmark_extended.csv');g=read(a,'statistical_groups/groups_0.60.csv');rows=[];di=[];cfg=[]
assert z.testzip() is None
for model in ['DistMult','ComplEx']:
 for s in range(5):
  p=f'final/{model}/seed{s}/';r=json.loads(z.read(p+'COMPLETED.json'));c=r['config'];cfg.append(c);assert c['script']==sha(z.read('E12B_final_train.py'));assert c['evaluator']==sha(u.read('tie_aware_metrics.py'))
  for f,h in r['hashes'].items():assert sha(z.read(p+f))==h
  split=f'splits/disease_splits_seed{s}.csv';assert c['splits'][s]==sha(a.read(split));sp=read(a,split).query("split=='test'").set_index('disease_index');t=read(z,p+'per_disease.csv').set_index('disease_index');assert t.index.is_unique and set(t.index)==set(sp.index);assert (t.positive_count==sp.indication_count.reindex(t.index)).all();assert np.isfinite(t[m]).all().all() and ((t[m]>=0)&(t[m]<=1)).all().all()
  hist=read(z,p+'validation_history.csv');best=hist.sort_values(['ndcg@10','average_precision','mrr'],ascending=False,kind='stable').iloc[0];sel=json.loads(z.read(p+'SELECTION.json'));assert best.epoch==r['selected']['epoch']==sel['epoch'];assert sel['history_sha256']==sha(z.read(p+'validation_history.csv'));assert sel['config']==c
  with np.load(io.BytesIO(z.read(p+'scores.npz'))) as n,np.load(io.BytesIO(a.read(p+'scores.npz'))) as prev:
   sc=n['scores'];y=n['labels'];ids=n['disease_ids'];drugs=n['drug_ids'];assert sc.shape==y.shape==(len(t),7957);assert np.isfinite(sc).all();assert np.array_equal(ids,prev['disease_ids']) and np.array_equal(drugs,prev['drug_ids']) and np.array_equal(y,prev['labels']);P=y.sum(1);assert np.array_equal(P,t.loc[ids].positive_count);ranks=rankdata(sc,axis=1);auc=((ranks*y).sum(1)-P*(P+1)/2)/(P*(7957-P));assert np.allclose(auc,t.loc[ids].auroc,atol=1e-10)
  di.append(dict(model=model,seed=s,epochs_run=len(hist),selected_epoch=int(best.epoch),validation_ndcg=best['ndcg@10'],test_ndcg=t['ndcg@10'].mean(),test_auc=auc.mean(),gpu=r['gpu']));t=t.reset_index();t['Model']=model+'-B';t['Seed']=s;rows.append(t)
assert all(c==cfg[0] for c in cfg);new=pd.concat(rows);assert len(new)==2684;d=pd.concat([old,new],ignore_index=True);assert len(d)==12078;assert d.groupby(['Seed','disease_index']).Model.nunique().eq(9).all();seed=d.groupby(['Model','Seed'])[m].mean();summary=seed.groupby('Model').agg(['mean','std']);summary.to_csv(o/'summary.csv');seed.to_csv(o/'per_seed.csv');pd.DataFrame(di).to_csv(o/'diagnostics.csv',index=False);new.to_csv(o/'e12b_per_disease.csv',index=False)
p=d.pivot(index=['Seed','disease_index'],columns='Model',values=m);rng=np.random.default_rng(20261210);out=[]
for x,y in [('OST','DistMult-B'),('OST','ComplEx-B'),('DistMult-B','DistMult'),('ComplEx-B','ComplEx')]:
 delta=(p.xs(x,axis=1,level=1)-p.xs(y,axis=1,level=1)).groupby('disease_index').mean().reset_index().merge(g[['disease_index','split_group']],validate='one_to_one');assert len(delta)==898
 sums=delta.groupby('split_group')[m].sum().to_numpy();sizes=delta.groupby('split_group').size().to_numpy();C=len(sizes);N=sum(sizes);obs=sums.sum(0)/N;bs=[];perm=[]
 for _ in range(20):
  ix=rng.integers(C,size=(500,C));bs.append(sums[ix].sum(1)/sizes[ix].sum(1)[:,None]);sign=rng.choice([-1,1],size=(500,C));perm.append(sign@sums/N)
 lo,hi=np.quantile(np.concatenate(bs),[.025,.975],axis=0);pv=(1+(abs(np.concatenate(perm))>=abs(obs)).sum(0))/10001
 for j,k in enumerate(m):out.append(dict(contrast=x+' minus '+y,metric=k,diseases=N,clusters=C,mean_difference=obs[j],ci_low=lo[j],ci_high=hi[j],p=pv[j]))
r=pd.DataFrame(out);r['p_holm']=multipletests(r.p,method='holm')[1];r.to_csv(o/'paired_statistics.csv',index=False)
print(seed.groupby('Model').mean().round(6).to_string());print(pd.DataFrame(di).to_string(index=False));print(r[r.metric=='ndcg@10'].to_string(index=False));print('significant',sum(r.p_holm<.05))
