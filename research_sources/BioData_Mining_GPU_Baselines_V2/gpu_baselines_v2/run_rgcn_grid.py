"""Validation-only R-GCN grid, resumable by completed manifest. No test evaluation before selection."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
import numpy as np
from run_transfer import sha, HASH
ROOT=Path(__file__).resolve().parent
GRID=[(64,8,.001,5),(64,8,.0003,5),(128,8,.001,5),(64,16,.001,10)]
def main():
 p=argparse.ArgumentParser(); p.add_argument('--kg',required=True,type=Path); p.add_argument('--out',required=True,type=Path); p.add_argument('--seeds',default='0'); a=p.parse_args(); assert sha(a.kg)==HASH
 for seed in map(int,a.seeds.split(',')):
  folder=a.out/f'seed_{seed}'; folder.mkdir(parents=True,exist_ok=True); split=ROOT/'splits'/f'disease_splits_seed{seed}.csv'
  def run(stage,directory,cfg,epochs=None):
   directory.mkdir(parents=True,exist_ok=True); manifest=directory/'manifest.json'; dim,bases,lr,neg=cfg
   if manifest.exists():
    r=json.loads(manifest.read_text()); assert r['status']=='training_complete' and r['kg_sha256']==HASH and r['config']['dimension']==dim and r['config']['num_bases']==bases and r['config']['lr']==lr and r['config']['negative_ratio']==neg and (directory/'scores.npz').exists() and (directory/'checkpoint.pt').exists(); return r
   cmd=[sys.executable,str(ROOT/'train_rgcn_disease_v3.py'),'--kg',str(a.kg),'--split-csv',str(split),'--stage',stage,'--dimension',str(dim),'--num-bases',str(bases),'--lr',str(lr),'--negative-ratio',str(neg),'--epochs','100','--patience','15','--checkpoint',str(directory/'checkpoint.pt'),'--history',str(directory/'history.csv'),'--per-disease',str(directory/'per_disease.csv'),'--scores',str(directory/'scores.npz'),'--output-manifest',str(manifest)]
   if epochs is not None: cmd+=['--selected-epochs',str(epochs)]
   subprocess.run(cmd,check=True); return json.loads(manifest.read_text())
  results=[]
  for i,cfg in enumerate(GRID):
   r=run('tuning',folder/f'config_{i}',cfg); results.append(dict(index=i,dimension=cfg[0],bases=cfg[1],lr=cfg[2],negative_ratio=cfg[3],epoch=r['best_epoch'],ndcg=r['best_validation_key'][0],ap=r['best_validation_key'][1],mrr=r['best_validation_key'][2]))
  g=pd.DataFrame(results).sort_values(['ndcg','ap','mrr','index'],ascending=[False,False,False,True]); g.to_csv(folder/'validation_grid.csv',index=False); best=g.iloc[0]; i=int(best['index']); epochs=int(best.epoch)
  (folder/'selection.json').write_text(json.dumps(dict(config_index=i,epochs=epochs,criterion='validation NDCG@10, AP, MRR; config index'),indent=2))
  run('final',folder/'final',GRID[i],epochs)
if __name__=='__main__': main()
