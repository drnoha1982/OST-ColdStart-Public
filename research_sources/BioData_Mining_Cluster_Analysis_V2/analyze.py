
import sys, zipfile, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

source=Path(sys.argv[1])
out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(source)
assert z.testzip() is None
df=pd.read_csv(z.open('unified_all_models_per_disease.csv'))
metrics=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
models=['OST','TFIDF','Popularity','R-GCN','Hybrid']
assert len(df)==6710 and not df.duplicated(['Model','Seed','disease_index']).any()
assert np.isfinite(df[metrics]).all().all()
assert df[metrics].ge(-1e-12).all().all() and df[metrics].le(1+1e-12).all().all()
df[metrics]=df[metrics].clip(0,1)
key=['Seed','disease_index']
ref=df[df.Model=='OST'].set_index(key).sort_index()
assert ref.groupby('disease_index').split_group.nunique().max()==1
assert ref.groupby('disease_index').positive_count.nunique().max()==1
assert ref.groupby('Seed').size().tolist()==[258,332,271,250,231]
assert ref.groupby('Seed').positive_count.sum().tolist()==[1576,2431,1759,1841,1614]
frames={}
for model in models:
    f=df[df.Model==model].set_index(key).sort_index()
    assert f.index.equals(ref.index)
    assert f.positive_count.equals(ref.positive_count)
    known=f.split_group.notna()
    assert (f.loc[known,'split_group']==ref.loc[known,'split_group']).all()
    f=f.copy(); f['split_group']=ref.split_group
    frames[model]=f
audit=[]
for s in range(5):
    grid=pd.read_csv(z.open(f'rgcn_v2_results/seed_{s}/validation_grid.csv'))
    sel=json.load(z.open(f'rgcn_v2_results/seed_{s}/selection.json'))
    best=grid.sort_values(['ndcg','ap','mrr','index'],ascending=[False,False,False,True]).iloc[0]
    assert best['index']==sel['config_index'] and best.epoch==sel['epochs']
    for stage in ['config_0','config_1','config_2','config_3','final']:
        man=json.load(z.open(f'rgcn_v2_results/seed_{s}/{stage}/manifest.json'))
        assert man['held_out_therapeutic_leakage']==0 and man['status']=='training_complete'
        assert man.get('external_labels_read') is False
    assert man['config']['selected_epochs']==sel['epochs']
    assert man['final_test_metrics']['evaluated_diseases']==len(ref.loc[s])
    assert man['final_test_metrics']['evaluation_indications']==ref.loc[s].positive_count.sum()
    for model,path in [('R-GCN',f'rgcn_v2_results/seed_{s}/final/per_disease.csv'),('Hybrid',f'hybrid_v2_results/Hybrid_seed{s}_per_disease.csv')]:
        actual=pd.read_csv(z.open(path)).set_index('disease_index').sort_index()
        assert actual.index.equals(frames[model].loc[s].index)
        np.testing.assert_allclose(actual[metrics],frames[model].loc[s,metrics],atol=1e-12,rtol=0)
    ag=pd.read_csv(z.open(f'hybrid_v2_results/seed{s}_validation_grid.csv'))
    ab=ag.sort_values(['ndcg@10','average_precision','mrr'],ascending=False).iloc[0]
    if ab.alpha==1:
        np.testing.assert_allclose(frames['Hybrid'].loc[s,metrics],ref.loc[s,metrics],atol=1e-12,rtol=0)
    audit.append(dict(seed=s,config=int(best['index']),dimension=int(best.dimension),bases=int(best.bases),lr=best.lr,negative_ratio=int(best.negative_ratio),epoch=int(best.epoch),validation_ndcg=best.ndcg,alpha=ab.alpha,hybrid_validation_ndcg=ab['ndcg@10']))
pd.DataFrame(audit).to_csv(out/'selection_audit.csv',index=False)
# Cluster bootstrap, preserving all seed observations for each group.
# Estimand: equal-weight mean of the five disease-level seed means.
groups, gi=np.unique(ref.split_group,return_inverse=True)
seed=ref.index.get_level_values('Seed').to_numpy()
G=len(groups); R=10000
counts=np.zeros((G,5))
np.add.at(counts,(gi,seed),1)
rng=np.random.default_rng(20261126)
w=rng.multinomial(G,np.ones(G)/G,size=R)
den=w@counts
assert (den>0).all()
sign=rng.choice(np.array([-1,1],dtype=np.int8),size=(R,G))
def stats(x):
    sums=np.zeros((G,5,x.shape[1]))
    np.add.at(sums,(gi,seed),x)
    point=(sums.sum(axis=0)/counts.sum(axis=0)[:,None]).mean(axis=0)
    boot=np.stack([(w@sums[:,:,j]/den).mean(axis=1) for j in range(x.shape[1])],axis=1)
    contribution=(sums/counts.sum(axis=0)[None,:,None]).mean(axis=1)
    null=sign@contribution
    p=(1+(np.abs(null)>=np.abs(point)[None,:]-1e-15).sum(axis=0))/(R+1)
    return point,np.quantile(boot,[.025,.975],axis=0),p
def holm(p):
    p=np.asarray(p); order=np.argsort(p)
    adj=np.empty_like(p)
    adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return adj
ci=[]; paired=[]
for model in models:
    point,interval,_=stats(frames[model][metrics].to_numpy())
    for j,m in enumerate(metrics):
        ci.append(dict(model=model,metric=m,mean=point[j],lower=interval[0,j],upper=interval[1,j]))
    if model=='OST': continue
    point,interval,p=stats(ref[metrics].to_numpy()-frames[model][metrics].to_numpy())
    for j,m in enumerate(metrics):
        paired.append(dict(comparator=model,metric=m,difference=point[j],lower=interval[0,j],upper=interval[1,j],p=p[j]))
paired=pd.DataFrame(paired)
paired['p_holm_all24']=holm(paired.p)
paired['p_holm_within_comparator']=paired.groupby('comparator').p.transform(holm)
paired.to_csv(out/'paired_cluster_tests.csv',index=False)
pd.DataFrame(ci).to_csv(out/'cluster_confidence_intervals.csv',index=False)
# strata: pooled descriptive means; shared disease-seed rows across models
strata=[]
for model,f in frames.items():
    f=f.copy()
    f['stratum']=pd.cut(f.positive_count,[0,1,3,10,np.inf],labels=['1','2-3','4-10','11+'])
    f['random_hits10']=hypergeom.sf(0,7957,f.positive_count,10)
    for name,g in f.groupby('stratum',observed=True):
        strata.append(dict(model=model,stratum=name,records=len(g),unique_diseases=g.index.get_level_values('disease_index').nunique(),groups=g.split_group.nunique(),random_hits10=g.random_hits10.mean(),**g[metrics].mean().to_dict()))
pd.DataFrame(strata).to_csv(out/'indication_size_strata.csv',index=False)
# Equal stratum weights as descriptive sensitivity; within stratum pooled observations
st=pd.DataFrame(strata)
st.groupby('model')[metrics].mean().to_csv(out/'equal_stratum_weighted_means.csv')
per=df.groupby(['Model','Seed'])[metrics].mean()
per.groupby('Model').agg(['mean','std']).to_csv(out/'aggregate_verified.csv')
meta=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),groups=G,unique_diseases=ref.index.get_level_values('disease_index').nunique(),records=len(ref),resamples=R,random_seed=20261126,estimand='equal-weight mean across five fixed seed-level disease means',inference='conditional on fitted models and splits; paired group sign-flip assumes symmetry/exchangeability; not full retraining uncertainty',strata='pooled descriptive disease-seed observations; equal-stratum weighting sensitivity not a causal adjustment')
(out/'analysis_manifest.json').write_text(json.dumps(meta,indent=2))
print(paired.to_string(index=False))
