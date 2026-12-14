from pathlib import Path
import zipfile,io
import pandas as pd,numpy as np
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfTransformer
from graph_context import build_transfer_cache,smoothed_context
from run_transfer import score,sha,HASH
root=Path(__file__).resolve().parent.parent; w=root/'similarity'; kg=w/'no_dup_kg.csv'; assert sha(kg)==HASH
X,D,R,Y,A=build_transfer_cache(kg,w/'cache',400000)
base=normalize(TfidfTransformer(norm=None).fit_transform(X),axis=1).tocsr(); row={int(d):i for i,d in enumerate(D)}
b=zipfile.ZipFile(root/'BioData_Mining_Unified_Transfer_V2.zip'); lz=zipfile.ZipFile(root/'Leakage_Sensitivity_Analysis_V3.zip'); out=[]
for seed in range(5):
 f=next(n for n in lz.namelist() if n.endswith(f'/0.80/disease_splits_seed{seed}.csv')); df=pd.read_csv(io.BytesIO(lz.read(f))).sort_values('disease_index'); te=df[df.split=='test']; final=np.sort([row[d] for d in df[df.split!='test'].disease_index]); e=[row[d] for d in te.disease_index]; g=pd.read_csv(io.BytesIO(b.read(f'results/validation_grid_seed{seed}.csv'))).iloc[0]; C=smoothed_context(base,A,float(g.strength)); sim=(C[e]@C[final].T).toarray(); S=score(sim,Y[final].astype(np.float32),int(g.k),float(g.power)); ref=np.load(io.BytesIO(b.read(f'results/OST_seed{seed}_scores.npz'))); assert np.array_equal(ref['disease_ids'],te.disease_index); assert np.array_equal(R,ref['drug_ids']); assert np.array_equal(Y[e].toarray(),ref['labels']); delta=float(np.max(np.abs(S-ref['scores']))); print(seed,delta,flush=True); assert np.allclose(S,ref['scores'],atol=2e-6,rtol=1e-5); p=pd.read_csv(io.BytesIO(b.read(f'results/OST_seed{seed}_per_disease.csv'))); assert np.array_equal(p.disease_index,te.disease_index); p['max_similarity']=sim.max(axis=1); p['seed']=seed; out.append(p)
a=pd.concat(out); assert len(a)==1342; a.to_csv(w/'similarity_reconstructed.csv',index=False); a['bin']=pd.cut(a.max_similarity,[-np.inf,.05,.1,.2,.5,.95,np.inf]); print(a.groupby('bin',observed=False).agg(cases=('mrr','size'),mrr=('mrr','mean'),ndcg=('ndcg@10','mean'))); print('DONE',flush=True)
