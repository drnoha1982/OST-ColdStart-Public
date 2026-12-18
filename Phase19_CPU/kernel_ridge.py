"""New same-input supervised kernel ridge comparator, no iterative training.
Fixed a priori grid: 5 smoothing values x 8 ridge penalties, validation only.
Run: python kernel_ridge.py --cache ... --splits ... --out ...
Requires graph_context.py and tie_aware_metrics.py from original OST sources.
"""
import argparse, sys, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import eigh, solve
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfTransformer
from graph_context import smoothed_context
from tie_aware_metrics import expected_metrics
M=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
def evaluate(Y,S):
    return pd.DataFrame([expected_metrics(y,s) for y,s in zip(Y,S)])[M]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',type=Path,required=True); p.add_argument('--splits',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    X=sparse.load_npz(a.cache/'disease_context.npz'); A=sparse.load_npz(a.cache/'disease_disease_adjacency.npz'); Y=sparse.load_npz(a.cache/'indications.npz'); D=np.load(a.cache/'disease_indices.npy'); R=np.load(a.cache/'drug_indices.npy')
    assert len(R)==7957 and Y.nnz==9388
    base=normalize(TfidfTransformer(norm=None).fit_transform(X),axis=1).tocsr()
    strengths=[0,.25,.5,1,2]; penalties=[.0001,.001,.01,.1,1,10,100,1000]; C={l:smoothed_context(base,A,l) for l in strengths}
    index={int(d):i for i,d in enumerate(D)}; summary=[]
    for seed in range(5):
        df=pd.read_csv(a.splits/f'disease_splits_seed{seed}.csv').sort_values('disease_index')
        t,v,e=[np.array([index[x] for x in df.loc[df.split==s,'disease_index']]) for s in ['train','validation','test']]
        yv=Y[v].toarray(); ye=Y[e].toarray(); grid=[]
        active=np.flatnonzero(np.asarray(Y[t].sum(0)).ravel()); yt=Y[t][:,active].toarray().astype('float64')
        for l in strengths:
            ctx=C[l].astype('float64'); K=(ctx[t]@ctx[t].T).toarray(); Kv=(ctx[v]@ctx[t].T).toarray()
            eig,Q=eigh(K); assert eig.min()>-1e-8
            P=Kv@Q; T=Q.T@yt
            for alpha in penalties:
                S=np.zeros(yv.shape,dtype='float64'); S[:,active]=(P/(eig+alpha))@T
                metrics=evaluate(yv,S).mean().to_dict()
                grid.append({'strength':l,'alpha':alpha,**metrics})
        g=pd.DataFrame(grid).sort_values(['ndcg@10','average_precision','mrr','strength','alpha'],ascending=[False,False,False,True,True]); g.to_csv(a.out/f'validation_grid_seed{seed}.csv',index=False)
        l,alpha=float(g.iloc[0].strength),float(g.iloc[0].alpha); final=np.sort(np.r_[t,v]); ctx=C[l].astype('float64'); K=(ctx[final]@ctx[final].T).toarray(); Ke=(ctx[e]@ctx[final].T).toarray(); active=np.flatnonzero(np.asarray(Y[final].sum(0)).ravel()); yf=Y[final][:,active].toarray().astype('float64')
        K.flat[::len(final)+1]+=alpha; coef=solve(K,yf,assume_a='pos'); residual=np.max(np.abs(K@coef-yf)); S=np.zeros(ye.shape); S[:,active]=Ke@coef
        m=evaluate(ye,S); m['disease_index']=D[e]; m['positive_count']=ye.sum(1); m.to_csv(a.out/f'per_disease_seed{seed}.csv',index=False)
        np.savez_compressed(a.out/f'scores_seed{seed}.npz',scores=S,labels=ye,disease_ids=D[e],drug_ids=R)
        summary.append(dict(seed=seed,strength=l,alpha=alpha,max_solve_residual=residual,**m[M].mean().to_dict())); pd.DataFrame(summary).to_csv(a.out/'per_seed.csv',index=False); print(summary[-1],flush=True)
    pd.DataFrame(summary)[M].agg(['mean','std']).to_csv(a.out/'aggregate.csv')
if __name__=='__main__': main()
