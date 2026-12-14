"""Rebuild OST validation scores using frozen V2 settings; select fusion on validation only."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfTransformer
from run_transfer import score,evaluate,METRICS,HASH,sha
from graph_context import build_transfer_cache,smoothed_context
ROOT=Path(__file__).resolve().parent

def align(z,ids,drugs,labels):
 assert np.array_equal(z['disease_ids'],ids) and np.array_equal(z['drug_ids'],drugs) and np.array_equal(z['labels'],labels)
 return z['scores']
def percentile(x): return (rankdata(x,axis=1,method='average')-1)/(x.shape[1]-1)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--kg',required=True,type=Path); p.add_argument('--transfer',required=True,type=Path); p.add_argument('--rgcn',required=True,type=Path); p.add_argument('--out',required=True,type=Path); p.add_argument('--seeds',default='0'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); assert sha(a.kg)==HASH
 X,D,R,Y,A=build_transfer_cache(a.kg,a.out/'cache',400000); row={int(d):i for i,d in enumerate(D)}; base=normalize(TfidfTransformer(norm=None).fit_transform(X),axis=1).tocsr(); settings=pd.read_csv(a.transfer/'per_seed.csv')
 for seed in map(int,a.seeds.split(',')):
  s=pd.read_csv(ROOT/'splits'/f'disease_splits_seed{seed}.csv').sort_values('disease_index'); tr,va,te=[s[s.split==x] for x in ('train','validation','test')]; t,v,e=[np.array([row[d] for d in f.disease_index]) for f in (tr,va,te)]; yv=Y[v].toarray(); ye=Y[e].toarray(); cfg=settings[(settings.seed==seed)&(settings.model=='OST')].iloc[0]; C=smoothed_context(base,A,float(cfg.strength)); sv=score((C[v]@C[t].T).toarray(),Y[t].astype(np.float32),int(cfg.k),float(cfg.power)); folder=a.rgcn/f'seed_{seed}'; selection=json.loads((folder/'selection.json').read_text()); rv=align(np.load(folder/f"config_{selection['config_index']}"/'scores.npz'),va.disease_index.to_numpy(),R,yv); u,w=percentile(sv),percentile(rv); grid=[]
  for i in range(11):
   alpha=i/10; z=alpha*u+(1-alpha)*w; m=evaluate(yv,z,va.disease_index,va.split_group)[METRICS].mean().to_dict(); grid.append(dict(alpha=alpha,**m))
  g=pd.DataFrame(grid).sort_values(['ndcg@10','average_precision','mrr','alpha'],ascending=False); g.to_csv(a.out/f'seed{seed}_validation_grid.csv',index=False); alpha=float(g.iloc[0].alpha)
  st=align(np.load(a.transfer/f'OST_seed{seed}_scores.npz'),te.disease_index.to_numpy(),R,ye); rt=align(np.load(folder/'final'/'scores.npz'),te.disease_index.to_numpy(),R,ye); z=alpha*percentile(st)+(1-alpha)*percentile(rt); np.savez_compressed(a.out/f'Hybrid_seed{seed}_scores.npz',scores=z,labels=ye,disease_ids=te.disease_index.to_numpy(),drug_ids=R); evaluate(ye,z,te.disease_index,te.split_group).to_csv(a.out/f'Hybrid_seed{seed}_per_disease.csv',index=False)
if __name__=='__main__': main()
