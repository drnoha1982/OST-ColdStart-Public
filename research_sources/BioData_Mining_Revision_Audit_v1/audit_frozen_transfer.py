"""Replay archived configurations from original cached context; no tuning or source edits."""
import argparse,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

def run(root,out):
 sys.path.insert(0,str(root/'src'))
 from zsrepurpose.structural_transfer import build_indication_matrix,rows_for_split,score_transfer,evaluate_scores
 from zsrepurpose.smoothed_transfer import smoothed_context
 cache=root/'artifacts/context_cache'; d=np.load(cache/'disease_indices.npy'); r=np.load(cache/'drug_indices.npy')
 x=normalize(TfidfTransformer(norm=None,use_idf=True,smooth_idf=True).fit_transform(sparse.load_npz(cache/'disease_context.npz')),norm='l2',axis=1).tocsr(); a=sparse.load_npz(cache/'disease_disease_adjacency.npz')
 records=[]; diffs=[]
 for seed in range(5):
  key=f'seed_{seed}_treatment_grouped'; splitdir=root/'artifacts/splits'/key; saved=root/'results'/key/'ontology_smoothed_transfer'; split=pd.read_csv(splitdir/'disease_splits.csv'); cfg=json.loads((saved/'experiment_manifest.json').read_text()); y=build_indication_matrix(splitdir/'all_indication_edges.csv',d,r); tr=np.concatenate([rows_for_split(split,s,d) for s in ['train','validation']]); te=rows_for_split(split,'test',d); ctx=smoothed_context(x,a,cfg['best_smoothing_strength']); sim=(ctx[te]@ctx[tr].T).toarray().max(axis=1); scores=score_transfer(ctx,y,te,tr,cfg['best_k'],cfg['best_similarity_power']); new=evaluate_scores(d,scores,y,te,(10,20,50,100)); old=pd.read_csv(saved/'test_per_disease.csv'); cols=['mrr','average_precision','auroc','hits@10','ndcg@10','recall@10']; j=new.merge(old,on='disease_index',suffixes=('_replay','_archived'),validate='one_to_one'); diffs.append({'seed':seed,'n':len(j),**{m:float(np.max(np.abs(j[m+'_replay']-j[m+'_archived']))) for m in cols}})
  for i,t in enumerate(te):
   lab=y[t].toarray().ravel().astype(bool); sc=scores[i]; records.append({'seed':seed,'disease_index':int(d[t]),'max_similarity_raw':float(sim[i]),'positive_count':int(lab.sum()),'zero_score_positives':int((sc[lab]==0).sum()),'positive_score_candidates':int((sc>0).sum()),'all_zero':bool(np.all(sc==0))})
  np.savez_compressed(out/f'frozen_scores_seed{seed}.npz',disease_indices=d[te],drug_indices=r,scores=scores,labels=y[te].toarray())
 df=pd.DataFrame(records).merge(pd.concat([pd.read_csv(root/'artifacts/splits'/f'seed_{s}_treatment_grouped'/'disease_splits.csv').assign(seed=s) for s in range(5)])[['seed','disease_index','split_group','disease_name']],on=['seed','disease_index'],validate='one_to_one'); df.to_csv(out/'coverage_by_disease.csv',index=False); pd.DataFrame(diffs).to_csv(out/'replay_max_abs_difference.csv',index=False)
 print(pd.DataFrame(diffs).to_string(index=False)); print('n',len(df),'positives',df.positive_count.sum(),'zero positives',df.zero_score_positives.sum(),'all zero diseases',df.all_zero.sum(),'no supported positives',(df.zero_score_positives==df.positive_count).sum(),'similarity > 1',(df.max_similarity_raw>1).sum()); print(df.loc[df.max_similarity_raw>1,['seed','disease_name','max_similarity_raw']].to_string(index=False)); bins=[-np.inf,.05,.1,.2,.5,.95,1]; print('raw bins',pd.cut(df.max_similarity_raw,bins).value_counts(sort=False).to_string()); print('clipped bins',pd.cut(df.max_similarity_raw.clip(0,1),bins).value_counts(sort=False).to_string())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);run(a.root,a.out)
