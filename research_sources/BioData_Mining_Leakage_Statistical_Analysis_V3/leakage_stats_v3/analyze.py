import zipfile, io, hashlib, json, sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
P=Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data/Leakage_Sensitivity_Analysis_V3.zip'); O=Path(__file__).parent
z=zipfile.ZipFile(P); assert z.testzip() is None
read=lambda n:pd.read_csv(io.BytesIO(z.read(n)))
L='leakage_sensitivity_v3'; F='fixed_test_sensitivity_v3'; M=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']; models=['OST','TFIDF','Popularity']; conditions={L:['1.00','0.90','0.80','0.70','0.60','random'],F:['Unrestricted','Exact','J080','J060','Random_Exact','Random_J080','Random_J060']}
ids=np.load(io.BytesIO(z.read(L+'/disease_ids.npy'))); J=np.load(io.BytesIO(z.read(L+'/jaccard_matrix.npy'))); ng,g=connected_components(csr_matrix(J>=.6),directed=False); gm=dict(zip(ids,g)); assert ng==610
records=[]; audits=[]; splits={}
for phase,cs in conditions.items():
 for c in cs:
  root=f'{phase}/results/{c}'; summary=read(root+'/per_seed.csv'); assert len(summary)==15 and not summary.duplicated(['seed','model']).any()
  for s in range(5):
   sp=f'{phase}/splits/{c}/disease_splits_seed{s}.csv'; d=read(sp).set_index('disease_index').loc[ids]; splits[phase,c,s]=d
   assert len(d)==1363 and d.index.is_unique and d.groupby('split_group').split.nunique().max()==1
   a=json.loads(z.read(root+f'/audit_seed{s}.json')); assert a['split_sha256']==hashlib.sha256(z.read(sp)).hexdigest(); assert a['graph_sha256']=='d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823'; assert all(a[k] for k in ['therapeutic_context_excluded','train_labels_only_for_validation','train_validation_labels_only_for_test']); assert a['group_overlap']==0
   t=d[d.split=='test'].sort_index(); final=d.split.isin(['train','validation']).to_numpy(); test=d.split.eq('test').to_numpy(); residual=J[np.ix_(test,final)].max(1)
   if phase==L and c!='random': assert not ((J>=float(c)) & (d.split.to_numpy()[:,None]!=d.split.to_numpy()[None,:])).any()
   if phase==F:
    assert a['excluded_count']==int(d.split.eq('excluded').sum())
    if c in ['Exact','J080','J060']: assert (residual<{'Exact':1,'J080':.8,'J060':.6}[c]).all()
   audits.append([phase,c,s,len(t),int(t.indication_count.sum()),int(final.sum()),float(residual.mean())])
   for m in models:
    x=read(root+f'/{m}_seed{s}_per_disease.csv').sort_values('disease_index'); assert np.array_equal(x.disease_index,t.index); assert np.array_equal(x.positive_count,t.indication_count); v=x[M].to_numpy(); assert np.isfinite(v).all() and v.min()>=-1e-12 and v.max()<=1+1e-12; assert np.allclose(v.mean(0),summary.loc[(summary.seed==s)&(summary.model==m),M].to_numpy().ravel(),atol=1e-10,rtol=0)
    x[M]=x[M].clip(0,1); x=x.assign(phase=phase,condition=c,seed=s,model=m,cluster=x.disease_index.map(gm)); records.append(x)
for s in range(5):
 b=splits[F,'Unrestricted',s];
 for c in conditions[F]:
  d=splits[F,c,s]; assert d.split.eq('test').equals(b.split.eq('test')) and d.split.eq('validation').equals(b.split.eq('validation'))
  if c.startswith('Random_'): assert d.split.eq('train').sum()==splits[F,c[7:],s].split.eq('train').sum()
R=pd.concat(records,ignore_index=True); pd.DataFrame(audits,columns=['phase','condition','seed','test_n','test_indications','final_train_n','mean_max_jaccard']).to_csv(O/'audit.csv',index=False)
print('audit',len(records),len(R),R.disease_index.nunique(),R.cluster.nunique(),flush=True)
# Same global clusters for all comparisons, preserving dependence across seeds.
rng=np.random.default_rng(20261126); B=10000
weights=rng.multinomial(ng,np.full(ng,1/ng),size=B).astype('float64'); signs=rng.choice([-1.,1.],size=(B,ng))
def calc(x):
 n=np.zeros((ng,5)); a=np.zeros((ng,5,len(M))); np.add.at(n,(x.cluster,x.seed),1); np.add.at(a,(x.cluster,x.seed),x[M].to_numpy()); den=n.sum(0); point=(a.sum(0)/den[:,None]).mean(0); bd=weights@n; valid=(bd>0).all(1); boot=((weights@a.reshape(ng,-1)).reshape(B,5,len(M))[valid]/bd[valid,:,None]).mean(1); lo,hi=np.quantile(boot,[.025,.975],axis=0); contrib=(a/den[None,:,None]).mean(1); null=signs@contrib; p=(1+(np.abs(null)>=np.abs(point)-1e-14).sum(0))/(B+1); return point,lo,hi,p
ci=[]; tests=[]
for (phase,c,m),x in R.groupby(['phase','condition','model']):
 p,l,h,_=calc(x); ci.extend([[phase,c,m,k,*v] for k,v in zip(M,zip(p,l,h))])
def paired(phase,c,m,c2,m2,family):
 x=R[(R.phase==phase)&(R.condition==c)&(R.model==m)]; y=R[(R.phase==phase)&(R.condition==c2)&(R.model==m2)]; a=x.merge(y,on=['seed','disease_index','cluster'],validate='one_to_one',suffixes=('_a','_b')); assert len(a)==len(x)==len(y); assert (a.positive_count_a==a.positive_count_b).all();
 for k in M:a[k]=a[k+'_a']-a[k+'_b']
 p,l,h,pv=calc(a); tests.extend([[family,phase,c,m,c2,m2,k,*v,len(a),a.cluster.nunique()] for k,v in zip(M,zip(p,l,h,pv))])
for phase,cs in conditions.items():
 for c in cs:
  for m in models[1:]:paired(phase,c,'OST',c,m,'model_comparisons')
for c in ['Exact','J080','J060']:
 for m in models:paired(F,c,m,'Random_'+c,m,'matched_removal')
C=pd.DataFrame(ci,columns=['phase','condition','model','metric','mean','ci_low','ci_high']); C.to_csv(O/'confidence_intervals.csv',index=False)
T=pd.DataFrame(tests,columns=['family','phase','condition_a','model_a','condition_b','model_b','metric','difference','ci_low','ci_high','p_raw','n','clusters']); T['p_holm']=np.nan
# one correction across all 210 contrasts
ix=T.p_raw.sort_values().index; T.loc[ix,'p_holm']=np.minimum(1,np.maximum.accumulate(T.loc[ix,'p_raw'].to_numpy()*np.arange(len(T),0,-1))); T.to_csv(O/'paired_tests.csv',index=False)
print(T[(T.metric=='ndcg@10') & (T.family=='matched_removal')].to_string(index=False)); print(T[(T.metric=='ndcg@10') & (T.model_a=='OST') & (T.model_b=='TFIDF')][['condition_a','difference','ci_low','ci_high','p_holm']].to_string(index=False)); print('tests',len(T),'significant',sum(T.p_holm<.05))
