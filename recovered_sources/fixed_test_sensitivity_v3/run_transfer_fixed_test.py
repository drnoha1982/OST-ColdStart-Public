import argparse, hashlib, json, itertools, platform, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfTransformer
from graph_context import build_transfer_cache, smoothed_context
from tie_aware_metrics import expected_metrics
HASH='d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823'
METRICS=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def score(sim,Y,k,p):
 ix=np.argsort(-sim,axis=1,kind='stable')[:,:k]; w=np.maximum(np.take_along_axis(sim,ix,axis=1),0)**p
 z=w.sum(axis=1,keepdims=True); w=np.divide(w,z,out=np.zeros_like(w),where=z>0)
 W=np.zeros_like(sim); np.put_along_axis(W,ix,w,axis=1)
 return np.asarray(W@Y)
def evaluate(Y,S,ids,groups):
 rows=[]
 for y,s,d,g in zip(Y,S,ids,groups):
  r=expected_metrics(y,s); r.update(disease_index=int(d),split_group=g,positive_count=int(y.sum()),positive_nonzero=int(((y==1)&(s>0)).sum()),all_zero=bool(np.all(s==0))); rows.append(r)
 return pd.DataFrame(rows)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--kg',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--splits',type=Path,default=Path(__file__).parent/'splits'); p.add_argument('--seeds',default='0,1,2,3,4'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
 assert sha(a.kg)==HASH,'Wrong graph hash'
 cache=a.out/('cache_'+HASH[:12]); X,D,R,Y,A=build_transfer_cache(a.kg,cache,400000); assert len(R)==7957 and Y.nnz==9388 and (np.asarray(Y.sum(1)).ravel()>0).sum()==1363
 base=normalize(TfidfTransformer(norm=None).fit_transform(X),axis=1).tocsr(); C={l:smoothed_context(base,A,l) for l in [0,.25,.5,1,2]}; row={int(d):i for i,d in enumerate(D)}; summary=[]
 for seed in map(int,a.seeds.split(',')):
  f=a.splits/f'disease_splits_seed{seed}.csv'; df=pd.read_csv(f).sort_values('disease_index'); assert len(df)==1363 and df.disease_index.is_unique and df.groupby('split_group')['split'].nunique().max()==1
  assert set(df.disease_index)==set(D[np.asarray(Y.sum(1)).ravel()>0]); assert np.array_equal(df.indication_count.to_numpy(),np.asarray(Y[[row[d] for d in df.disease_index]].sum(1)).ravel())
  tr,va,te=[df[df.split==s] for s in ['train','validation','test']]; assert set(df.split).issubset({'train','validation','test','excluded'}); assert len(tr)+len(va)+len(te)+int((df.split=='excluded').sum())==1363
  rr=lambda d:np.array([row[x] for x in d.disease_index]); t,v,e=map(rr,[tr,va,te]); final=np.sort(np.r_[t,v]); yv=Y[v].toarray(); ye=Y[e].toarray(); grid=[]
  for l,ctx in C.items():
   sim=(ctx[v]@ctx[t].T).toarray(); yt=Y[t].astype(np.float32)
   for k,pow in itertools.product([5,20,50,100],[1.,2.]):
    S=score(sim,yt,k,pow); m=evaluate(yv,S,va.disease_index,va.split_group)[METRICS].mean().to_dict(); grid.append(dict(strength=l,k=k,power=pow,**m))
  g=pd.DataFrame(grid).sort_values(['ndcg@10','average_precision','mrr','strength','k','power'],ascending=[False,False,False,True,True,True]); g.to_csv(a.out/f'validation_grid_seed{seed}.csv',index=False)
  for name,b in [('OST',g.iloc[0]),('TFIDF',g[g.strength==0].iloc[0]),('Popularity',None)]:
   if b is None: S=np.broadcast_to(np.asarray(Y[final].sum(0)).ravel(),ye.shape).copy(); cfg={}
   else:
    l,k,pow=float(b.strength),int(b.k),float(b.power); cfg=dict(strength=l,k=k,power=pow); S=score((C[l][e]@C[l][final].T).toarray(),Y[final].astype(np.float32),k,pow)
   res=evaluate(ye,S,te.disease_index,te.split_group); res.to_csv(a.out/f'{name}_seed{seed}_per_disease.csv',index=False); np.savez_compressed(a.out/f'{name}_seed{seed}_scores.npz',scores=S,labels=ye,disease_ids=te.disease_index.to_numpy(),drug_ids=R)
   summary.append(dict(seed=seed,model=name,**cfg,**res[METRICS].mean().to_dict())); print(seed,name,summary[-1],flush=True)
  pd.DataFrame(summary).to_csv(a.out/'per_seed.csv',index=False)
  (a.out/f'audit_seed{seed}.json').write_text(json.dumps(dict(graph_sha256=HASH,split_sha256=sha(f),counts={s:len(d) for s,d in zip(['train','validation','test'],[tr,va,te])},excluded_count=int((df.split=='excluded').sum()),group_overlap=0,therapeutic_context_excluded=True,train_labels_only_for_validation=True,train_validation_labels_only_for_test=True),indent=2))
 pd.DataFrame(summary).groupby('model')[METRICS].agg(['mean','std']).to_csv(a.out/'aggregate.csv'); (a.out/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform()),indent=2))
if __name__=='__main__': main()
