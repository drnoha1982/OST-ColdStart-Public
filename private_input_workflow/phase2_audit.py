from pathlib import Path
import zipfile, re, json, hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'phase2_verified'; OUT.mkdir(exist_ok=True)
M=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
Z=zipfile.ZipFile(ROOT/'Leakage_Sensitivity_Analysis_V3.zip')
frames=[]
for name in Z.namelist():
 m=re.fullmatch(r'([^/]+)/results/([^/]+)/(OST|TFIDF|Popularity)_seed(\d+)_per_disease.csv',name)
 if not m: continue
 phase,cond,model,seed=m.groups(); seed=int(seed)
 d=pd.read_csv(Z.open(name)); assert d.disease_index.is_unique and np.isfinite(d[M]).all().all()
 assert ((d[M]>=-1e-8)&(d[M]<=1+1e-8)).all().all()
 s=pd.read_csv(Z.open(f'{phase}/splits/{cond}/disease_splits_seed{seed}.csv'))
 t=s[s['split'].str.lower()=='test']; assert set(t.disease_index)==set(d.disease_index)
 assert d.set_index('disease_index').positive_count.sort_index().equals(t.set_index('disease_index').indication_count.sort_index())
 d=d.assign(phase=phase,Condition=cond,model=model,seed=seed); frames.append(d)
D=pd.concat(frames,ignore_index=True); assert len(D)==53193
per=D.groupby(['phase','Condition','model','seed'])[M].mean().reset_index(); assert len(per)==195
for phase in per.phase.unique():
 orig=pd.read_csv(Z.open(f'{phase}/'+('sensitivity_per_seed.csv' if phase.startswith('leakage') else 'fixed_test_per_seed.csv')),dtype={'Condition':str})
 cur=per[per.phase==phase].merge(orig,on=['Condition','model','seed'],suffixes=('_new','_old'),validate='one_to_one'); assert len(cur)==len(orig)
 assert max(abs(cur[x+'_new']-cur[x+'_old']).max() for x in M)<1e-10
fixed=D[D.phase.str.startswith('fixed')];
for seed,g in fixed.groupby('seed'):
 assert len({tuple(sorted(x.disease_index)) for _,x in g.groupby(['Condition','model'])})==1
 assert g.groupby(['Condition','model']).size().eq(273).all()
per.to_csv(OUT/'E10_per_seed_verified.csv',index=False)
per.groupby(['phase','Condition','model'])[M].agg(['mean','std']).to_csv(OUT/'E10_summary_verified.csv')
# E11 recompute macro results from disease records
z=zipfile.ZipFile(ROOT/'E11_Complete_Results_V4.zip'); d=pd.read_csv(z.open('e11_all_per_disease.csv'))
assert len(d)==151050 and not d.duplicated(['protocol','family_id','seed','model','disease_index']).any()
assert np.isfinite(d[M]).all().all(); assert ((d[M]>=-1e-8)&(d[M]<=1+1e-8)).all().all()
p=d.groupby(['protocol','family_id','seed','model'])[M].mean().reset_index(); assert len(p)==1410
orig=pd.read_csv(z.open('e11_all_per_seed.csv')); a=p.merge(orig,on=['protocol','family_id','seed','model'],suffixes=('_new','_old'),validate='one_to_one'); assert len(a)==1410; assert max(abs(a[x+'_new']-a[x+'_old']).max() for x in M)<1e-10
macro=d.groupby(['protocol','model','disease_index'])[M].mean().groupby(level=[0,1]).mean().reset_index(); fam=p.groupby(['protocol','model','family_id'])[M].mean().groupby(level=[0,1]).mean().reset_index(); macro.to_csv(OUT/'E11_disease_macro_verified.csv',index=False);fam.to_csv(OUT/'E11_family_macro_verified.csv',index=False)
a=pd.read_csv(z.open('family_holdout_split_audit.csv'));b=pd.read_csv(z.open('strict_family_split_audit.csv'));assert len(a)==len(b)==235;assert (a.Family_leakage==0).all() and (b.Fraction_ge_080==0).all(); assert (b.Fraction_exact==0).all();
# check same test ID membership within family and seed, all models and both protocols
for _,g in d.groupby(['family_id','seed']): assert len({tuple(sorted(x.disease_index)) for _,x in g.groupby(['protocol','model'])})==1
# external candidate inventory
z=zipfile.ZipFile(ROOT/'E13_Candidate_Extraction.zip'); c=pd.read_csv(z.open('e13_novel_predictions_all.csv')); print('candidate columns',c.columns.tolist()); print(c.head(1).to_string(index=False));
review=pd.read_csv(ROOT/'E13_Clinical_Review_V2/candidate_evidence_review.csv'); assert review.candidate_id.is_unique and len(review)==28;assert review.evidence_url.notna().all();review.groupby('clinical_status').size().rename('unique_candidates').to_csv(OUT/'E13_evidence_category_counts.csv')
# archived temporal records and AUROC formula (single labelled positive vs rest)
t=pd.read_csv(ROOT/'revision_audit_v1/archived_fda_relation_audit.csv'); assert len(t)==11 and (t.score==0).all()
# negatives tied at zero have half credit, strictly higher have zero. Here each record has one target and all remaining candidates either tied or above.
calc=(t.tie_size-1)/(2*(t.candidates-1)); assert np.allclose(calc,t.auroc_query,atol=1e-10)
t.assign(recomputed_auroc=calc).to_csv(OUT/'E14_historical_11_relations_verified.csv',index=False)
closure=pd.read_csv(ROOT/'E14_Feasibility_Closure/closure_summary.csv');assert closure.pair_count.sum()==88
cpu=json.loads((ROOT/'E14_CPU_results/audit.json').read_text());assert cpu['confirmed_eligible_pairs']==0 and not cpu['model_scores_accessed']
print('E10 records',len(D),'runs',len(per),'E11 records',len(d),'runs',len(p),'unique diseases',d.disease_index.nunique()); print('E11 audit means',a.Mean_max_Jaccard.mean(),a.Fraction_ge_080.mean(),b.Mean_max_Jaccard.mean(),b.Additional_excluded.mean());print('Historical temporal mean AUROC',calc.mean(),'range',t.candidates.min(),t.candidates.max());print('Clinical review',review.clinical_status.value_counts().to_dict()); print('E14',cpu)
