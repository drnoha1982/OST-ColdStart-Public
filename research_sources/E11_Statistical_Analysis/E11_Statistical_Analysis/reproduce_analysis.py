import pandas as pd,numpy as np,zipfile,json,os
from statsmodels.stats.multitest import multipletests
z=zipfile.ZipFile('/mnt/data/E11_Complete_Results_V4.zip'); assert z.testzip() is None
read=lambda n:pd.read_csv(z.open(n+'.csv'))
d=read('e11_all_per_disease'); g=read('statistical_groups/groups_0.60'); mem=read('holdout_family_membership'); a=read('e11_execution_audit'); m=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']; keys=['protocol','family_id','seed','model','disease_index']; assert not d.duplicated(keys).any(); assert np.isfinite(d[m]).all().all(); assert d[m].min().min()>=-1e-8 and d[m].max().max()<=1+1e-8
assert len(a)==470 and a.model_evaluations.sum()==1410
assert not a.duplicated(['protocol','family_id','seed']).any()
assert d.groupby(['protocol','family_id','seed','model']).ngroups==1410
for _,x in d.groupby(['protocol','family_id','seed','model']): assert set(x.disease_index)==set(mem.loc[mem.family_id==x.family_id.iloc[0],'disease_index'])
assert (d.merge(g,on='disease_index').positive_count==d.merge(g,on='disease_index').indication_count).all()
seed=d.groupby(['protocol','family_id','family_name','seed','model'])[m].mean(); fam=seed.groupby(['protocol','family_id','family_name','model']).mean(); disease=d.groupby(['protocol','model','disease_index'])[m].mean();
for calc,name in [(seed,'e11_all_per_seed'),(fam,'e11_family_summary'),(disease,'e11_unique_disease_summary'),(fam.groupby(['protocol','model']).mean(),'e11_overall_summary'),(disease.groupby(['protocol','model']).mean(),'e11_disease_macro_summary')]:
 orig=read(name).set_index(calc.index.names).sort_index(); assert np.allclose(calc.sort_index()[m],orig[m],atol=1e-12)
print('unique',d.disease_index.nunique(),'groups',g[g.disease_index.isin(d.disease_index)].split_group.nunique(),'membership',mem.groupby('disease_index').size().describe().to_dict())
# paired disease averages, cluster bootstrap and sign flip conditional on observed families and fitted models
p=disease.reset_index().pivot(index='disease_index',columns=['protocol','model'],values=m).sort_index(); gg=g.set_index('disease_index').loc[p.index,'split_group']; cluster,idx=np.unique(gg,return_inverse=True); n=len(cluster); sizes=np.bincount(idx); rng=np.random.default_rng(20261127); B=10000
contrasts=[]; vectors=[]
for protocol in sorted(d.protocol.unique()):
 for comp in ['TFIDF','Popularity']:
  for metric in m:
   contrasts.append((protocol,'OST - '+comp,metric)); vectors.append((p[metric,protocol,'OST']-p[metric,protocol,comp]).to_numpy())
for model in ['OST','TFIDF','Popularity']:
 for metric in m:
  contrasts.append(('Strict - Family',model,metric)); vectors.append((p[metric,'E11_B_Strict',model]-p[metric,'E11_A_Family',model]).to_numpy())
V=np.array(vectors).T; sums=np.zeros((n,V.shape[1])); np.add.at(sums,idx,V); est=V.mean(0); boots=[]; perms=[]
for i in range(0,B,250):
 w=rng.multinomial(n,np.full(n,1/n),size=250); boots.append((w@sums)/(w@sizes)[:,None]); signs=rng.choice([-1,1],size=(250,n)); perms.append(signs@sums/len(V))
boot=np.concatenate(boots); perm=np.concatenate(perms); pv=(1+(np.abs(perm)>=np.abs(est)).sum(0))/(B+1); lo,hi=np.quantile(boot,[.025,.975],axis=0)
r=pd.DataFrame(contrasts,columns=['protocol','contrast','metric']); r=r.assign(mean_difference=est,ci_low=lo,ci_high=hi,p=pv,p_holm=multipletests(pv,method='holm')[1],disease_win_rate=(V>0).mean(0),paired_dz=est/V.std(0,ddof=1),n_diseases=len(V),n_clusters=n)
# family win rates, no independent inference
f=fam.reset_index().pivot(index=['protocol','family_id'],columns='model',values=m); wins=[]
for protocol in sorted(d.protocol.unique()):
 for comp in ['TFIDF','Popularity']:
  for metric in m:
   x=f.loc[protocol, (metric,'OST')]-f.loc[protocol,(metric,comp)]; wins.append([protocol,comp,metric,(x>0).sum(),(x==0).sum(),(x<0).sum(),x.mean()])
w=pd.DataFrame(wins,columns=['protocol','comparator','metric','wins','ties','losses','mean_difference'])
# count strata on unique disease averages
q=disease.reset_index().merge(g[['disease_index','indication_count']],on='disease_index'); q['count_bin']=pd.cut(q.indication_count,[0,1,3,10,np.inf],labels=['1','2-3','4-10','11+']); strata=q.groupby(['protocol','model','count_bin'],observed=True).agg(n=('disease_index','size'),**{x:(x,'mean') for x in m}).reset_index()
# descriptive membership sensitivity
q=q.merge(mem.groupby('disease_index').size().rename('family_count'),on='disease_index'); q['membership_bin']=pd.cut(q.family_count,[0,1,3, np.inf],labels=['1','2-3','4+']); overlap=q.groupby(['protocol','model','membership_bin'],observed=True).agg(n=('disease_index','size'),**{x:(x,'mean') for x in m}).reset_index()
out='/mnt/data/E11_Statistical_Analysis'; os.makedirs(out,exist_ok=True)
for x,name in [(r,'paired_cluster_statistics'),(w,'family_win_rates'),(strata,'indication_count_strata'),(overlap,'family_overlap_strata')]: x.to_csv(out+'/'+name+'.csv',index=False)
print(r[r.metric=='ndcg@10'].to_string(index=False)); print(w[w.metric=='ndcg@10'].to_string(index=False)); print(strata[['protocol','model','count_bin','n','ndcg@10']].to_string(index=False));print('significant',sum(r.p_holm<.05),'of',len(r));print('cluster max',sizes.max())
