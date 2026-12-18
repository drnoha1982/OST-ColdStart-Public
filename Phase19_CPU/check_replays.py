"""Compare newly generated arrays and metrics with frozen reference arrays."""
import argparse, csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--recomputed',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=[]
for model in ['OST','TFIDF','Popularity']:
 for seed in range(5):
  f=f'{model}_seed{seed}_scores.npz'
  with np.load(a.reference/f) as old,np.load(a.recomputed/f) as new:
   diff=float(np.max(np.abs(old['scores']-new['scores'])))
   align=all(np.array_equal(old[k],new[k]) for k in ['disease_ids','drug_ids','labels'])
   rows.append({'model':model,'seed':seed,'rows':len(old['disease_ids']),'candidates':len(old['drug_ids']),'labels_and_ids_identical':align,'maximum_absolute_score_difference':diff})
   assert align and diff==0,(f,align,diff)
with a.out.open('w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('PASS 15/15, scores identical, aligned ID and label arrays')
