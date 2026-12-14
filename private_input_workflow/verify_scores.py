"""Recompute primary benchmark metrics from archived score matrices."""
from pathlib import Path
import io, zipfile
import numpy as np
import pandas as pd
from tie_aware_metrics import expected_metrics
ROOT=Path(__file__).resolve().parent
M=['mrr','average_precision','hits@10','ndcg@10','recall@10','auroc']
archives={k:zipfile.ZipFile(ROOT/v) for k,v in {'transfer':'BioData_Mining_Unified_Transfer_V2.zip','recovery':'BioData_Recovery_Part1.zip','embedding':'E12B_Final_Results.zip','tx':'E15_Final_Results.zip'}.items()}
rows=[]
for seed in range(5):
    ref=None
    for model in ['OST','TFIDF','Popularity','R-GCN','Hybrid','DistMult','ComplEx','TxGNN adapted']:
        if model in ['OST','TFIDF','Popularity']: z=archives['transfer']; base=f'results/{model}_seed{seed}_'
        elif model=='R-GCN': z=archives['recovery'];base=f'rgcn_v2_results/seed_{seed}/final/'
        elif model=='Hybrid': z=archives['recovery'];base=f'hybrid_v2_results/Hybrid_seed{seed}_'
        elif model in ['DistMult','ComplEx']: z=archives['embedding'];base=f'final/{model}/seed{seed}/'
        else: z=archives['tx'];base=f'finetune_cpu_v1/seed{seed}/'
        with np.load(io.BytesIO(z.read(base+'scores.npz')),allow_pickle=False) as a:
            scores,labels,ids,drugs=(a[k] for k in ['scores','labels','disease_ids','drug_ids'])
        assert scores.shape==labels.shape==(len(ids),7957) and len(set(ids))==len(ids)
        assert np.isfinite(scores).all() and np.isin(labels,[0,1]).all()
        if ref is None: ref=(ids,drugs,labels)
        else:
            for x,y in zip(ref,(ids,drugs,labels)): assert np.array_equal(x,y),(model,seed,'alignment')
        old=pd.read_csv(z.open(base+'per_disease.csv')).set_index('disease_index').loc[ids]
        new=pd.DataFrame([expected_metrics(y,s) for y,s in zip(labels,scores)])[M]
        err=float(np.max(np.abs(new.to_numpy()-old[M].to_numpy())))
        assert err<1e-9,(model,seed,err)
        rows.append(dict(Model=model,Seed=seed,records=len(ids),max_abs_error=err,**new.mean().to_dict()))
        print(model,seed,len(ids),err,flush=True)
result=pd.DataFrame(rows);assert result.records.sum()==10736
ref=pd.read_csv(ROOT/'reference/per_seed.csv'); a=result.merge(ref,on=['Model','Seed'],suffixes=('_new','_ref'),validate='one_to_one');assert len(a)==40
for m in M: assert np.allclose(a[m+'_new'],a[m+'_ref'],rtol=0,atol=1e-9),m
out=ROOT/'output';out.mkdir(exist_ok=True);result.to_csv(out/'score_audit.csv',index=False)
print('PASS: 40 runs, 10736 disease-seed-model records, six metrics',flush=True)
