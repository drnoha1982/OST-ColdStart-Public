from pathlib import Path
import zipfile, io, json, hashlib
import numpy as np,pandas as pd
D=Path(__file__).parent
M=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
def read(z,n): return pd.read_csv(z.open(n))
U=zipfile.ZipFile(D/'Unified_Benchmark_Results_V2.zip'); T=zipfile.ZipFile(D/'BioData_Mining_Unified_Transfer_V2.zip'); B=zipfile.ZipFile(D/'E12B_Final_Results.zip'); X=zipfile.ZipFile(D/'E15_Final_Results.zip'); P=zipfile.ZipFile(D/'E15_TxGNN_OST_Paired_Analysis.zip'); L=zipfile.ZipFile(D/'Leakage_Sensitivity_Analysis_V3.zip')
a=read(U,'unified_all_models_per_disease.csv'); frames=[a]; audit=[]
for model,z in [('DistMult',B),('ComplEx',B),('TxGNN adapted',X)]:
 for s in range(5):
  base=f'finetune_cpu_v1/seed{s}/' if z==X else f'final/{model}/seed{s}/'
  r=read(z,base+'per_disease.csv'); meta=json.loads(z.read(base+'COMPLETED.json'))
  for name,h in meta['hashes'].items():
   data=P.read(f'best_models/seed{s}/best.pt') if z==X and name=='best.pt' else z.read(base+name)
   assert hashlib.sha256(data).hexdigest()==h,(model,s,name)
  r['Model']=model;r['Seed']=s;frames.append(r);audit.append([model,s,len(r),'Manifest hashes verified'])
f=pd.concat(frames,ignore_index=True); assert len(f)==10736 and not f.duplicated(['Model','Seed','disease_index']).any(); assert np.isfinite(f[M]).all().all(); assert f[M].ge(0).all().all() and f[M].le(1+1e-12).all().all()
ref=f[f.Model=='OST'].set_index(['Seed','disease_index']).sort_index(); cov=[]
for s,n in enumerate([258,332,271,250,231]):
 t=np.load(io.BytesIO(T.read(f'results/OST_seed{s}_scores.npz'))); y=t['labels'];sc=t['scores']; assert y.shape==sc.shape==(n,7957); assert np.isfinite(sc).all(); assert np.isin(y,[0,1]).all(); cov.append([s,n,int(y.sum()),int(((y==1)&(sc==0)).sum()),int((sc==0).all(1).sum())]);
for model,g in f.groupby('Model'):
 q=g.set_index(['Seed','disease_index']).sort_index(); assert q.index.equals(ref.index); assert (q.positive_count==ref.positive_count).all(); assert np.allclose(q.loc[q.positive_count==1,'mrr'],q.loc[q.positive_count==1,'average_precision'],atol=1e-10)
per=f.groupby(['Model','Seed'])[M].mean().reset_index(); mean=per.groupby('Model')[M].mean(); sd=per.groupby('Model')[M].std(); summary=mean.join(sd,rsuffix='_sd').reset_index(); print(summary.to_string(index=False)); print('coverage',cov)
clusters=read(L,'leakage_sensitivity_v3/groups_0.60.csv').set_index('disease_index').split_group
u=f.groupby(['Model','disease_index'])[M].mean().reset_index(); wide=u.pivot(index='disease_index',columns='Model',values=M); c=clusters.loc[wide.index].to_numpy(); assert len(wide)==898 and len(set(c))==423
models=[m for m in mean.index if m!='OST']; dif=np.column_stack([wide[(m,'OST')]-wide[(m,model)] for model in models for m in M]); sums=pd.DataFrame(dif).groupby(c).sum().to_numpy(); counts=pd.Series(c).value_counts().sort_index().to_numpy(); k=len(counts); rng=np.random.default_rng(20261212); N=10000; obs=sums.sum(0)/counts.sum(); w=rng.multinomial(k,np.ones(k)/k,size=N); boot=(w@sums)/(w@counts)[:,None]; flips=rng.choice([-1,1],size=(N,k)); null=flips@sums/counts.sum(); p=(1+(np.abs(null)>=np.abs(obs)).sum(0))/(N+1); order=np.argsort(p); adj=np.empty(len(p)); adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1))); lo,hi=np.quantile(boot,[.025,.975],axis=0); stats=pd.DataFrame(dict(comparator=np.repeat(models,6),metric=M*len(models),difference=obs,ci_low=lo,ci_high=hi,p_raw=p,p_holm_42=adj)); print(stats.to_string(index=False));
f['stratum']=pd.cut(f.positive_count,[0,1,3,10,np.inf],labels=['1','2–3','4–10','11+']); strata=f.groupby(['Model','stratum'],observed=True).agg(records=('disease_index','size'),unique_diseases=('disease_index','nunique'),**{m:(m,'mean') for m in M}).reset_index();
coverage=pd.DataFrame(cov,columns=['Seed','records','positive_labels','zero_score_positives','all_zero_diseases']);coverage['zero_fraction']=coverage.zero_score_positives/coverage.positive_labels
out=D/'phase1_verified';out.mkdir(exist_ok=True)
for name,df in [('summary',summary),('per_seed',per),('paired_42',stats),('coverage',coverage),('strata',strata),('manifest_audit',pd.DataFrame(audit,columns=['model','seed','records','status']))]:df.to_csv(out/(name+'.csv'),index=False)
print('DONE',len(f),len(stats),sum(adj<.05))
