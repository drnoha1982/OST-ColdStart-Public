import argparse, hashlib, json, random, io, zipfile, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
 D=Path(a.project); O=D/'additional_baselines_v5';O.mkdir(exist_ok=True); B=Path('/content/e12_work');B.mkdir(exist_ok=True,parents=True)
 assert torch.cuda.is_available(),'GPU unavailable';device='cuda';print(torch.cuda.get_device_name(0),flush=True)
 A=D/'BioData_Mining_Unified_Transfer_V2.zip';G=D/'PrimeKG_2021_Official_no_dup_kg.zip';K=B/'no_dup_kg.csv';H='d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823'
 if not K.exists() or sha(K)!=H:
  with zipfile.ZipFile(G) as z:
   n=[n for n in z.namelist() if Path(n).name==K.name];assert len(n)==1
   with z.open(n[0]) as src,K.open('wb') as dst: shutil.copyfileobj(src,dst)
 assert sha(K)==H
 with zipfile.ZipFile(A) as z:
  (B/'tie_aware_metrics.py').write_bytes(z.read('tie_aware_metrics.py'))
  splits=[pd.read_csv(io.BytesIO(z.read(f'splits/disease_splits_seed{s}.csv'))) for s in range(5)]
  split_hashes=[hashlib.sha256(z.read(f'splits/disease_splits_seed{s}.csv')).hexdigest() for s in range(5)]
  for s,df in enumerate(splits):
   with np.load(io.BytesIO(z.read(f'results/OST_seed{s}_scores.npz'))) as ar:
    assert set(ar['disease_ids'])==set(df.loc[df.split=='test','disease_index'])
 sys.path.insert(0,str(B));from tie_aware_metrics import expected_metrics
 g=pd.read_csv(K,usecols=['relation','x_index','y_index','x_type','y_type']);assert len(g)==4677488
 nodes=pd.concat([g[['x_index','x_type']].set_axis(['id','type'],axis=1),g[['y_index','y_type']].set_axis(['id','type'],axis=1)]).drop_duplicates();assert len(nodes)==123371 and nodes.id.is_unique
 ids=np.sort(nodes.id.to_numpy()); types=nodes.set_index('id').loc[ids,'type'].to_numpy();N=len(ids); drugs=np.flatnonzero(types=='drug');assert len(drugs)==7957
 h=np.searchsorted(ids,g.x_index);t=np.searchsorted(ids,g.y_index);rel_names=sorted(g.relation.unique());r=g.relation.map(dict(zip(rel_names,range(len(rel_names))))).to_numpy();R=len(rel_names);ir=rel_names.index('indication');ther=np.isin(r,[rel_names.index(x) for x in ['indication','contraindication','off-label use']]);assert ((types[h[ther]]=='drug')&(types[t[ther]]=='disease') | (types[t[ther]]=='drug')&(types[h[ther]]=='disease')).all()
 # Canonicalize therapeutic direction only. No inverse augmentation is used.
 rev=ther & (types[h]=='disease');h[rev],t[rev]=t[rev].copy(),h[rev].copy(); ind=np.unique(np.stack([h[r==ir],t[r==ir]],1),axis=0);assert len(ind)==9388 and len(np.unique(ind[:,1]))==1363
 triples=np.stack([h,r,t],1);del g,nodes
 type_names,typ=np.unique(types,return_inverse=True);pools=[torch.tensor(np.flatnonzero(typ==i),device=device) for i in range(len(type_names))]; typ_gpu=torch.tensor(typ,device=device);drug_gpu=torch.tensor(drugs,device=device)
 # Type-constrained tail corruption; reject observed training triples only.
 config={'kg':H,'script':sha(Path(__file__)),'evaluator':sha(B/'tie_aware_metrics.py'),'splits':split_hashes,'grid':[[64,.001],[64,.003],[128,.001],[128,.003]],'epochs':10,'batch':4096,'negative_count':1,'torch':torch.__version__}
 def train(model,dim,lr,seed,held,queries,epochs,tune):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  keep=~(ther & (np.isin(h,held)|np.isin(t,held))); tr=triples[keep];assert not (np.isin(tr[:,1],np.flatnonzero(np.isin(rel_names,['indication','contraindication','off-label use']))) & (np.isin(tr[:,0],held)|np.isin(tr[:,2],held))).any()
  print('retained',len(tr),'removed',int((~keep).sum()),'leakage=0',flush=True)
  T=torch.tensor(tr,device=device);keys=torch.sort(T[:,0]*(R*N)+T[:,1]*N+T[:,2]).values
  E=nn.Embedding(N,dim*(2 if model=='ComplEx' else 1),device=device);Q=nn.Embedding(R,E.embedding_dim,device=device);nn.init.xavier_uniform_(E.weight);nn.init.xavier_uniform_(Q.weight);opt=torch.optim.Adam(list(E.parameters())+list(Q.parameters()),lr=lr)
  def score(x,y,z):
   u,v,w=E(x),Q(y),E(z)
   if model=='DistMult':return (u*v*w).sum(-1)
   ur,ui=u.chunk(2,-1);vr,vi=v.chunk(2,-1);wr,wi=w.chunk(2,-1);return ((ur*vr-ui*vi)*wr+(ur*vi+ui*vr)*wi).sum(-1)
  def evaluate():
   rows=[];scores=[];labels=[]
   with torch.no_grad():
    for q in queries:
     y=np.isin(drugs,ind[ind[:,1]==q,0]).astype(np.uint8);s=score(drug_gpu,torch.full_like(drug_gpu,ir),torch.full_like(drug_gpu,int(q))).cpu().numpy();m=expected_metrics(y,s);m.update(disease_index=int(ids[q]),positive_count=int(y.sum()));rows.append(m);scores.append(s);labels.append(y)
   return pd.DataFrame(rows),np.stack(scores),np.stack(labels)
  best=None;hist=[]
  for epoch in range(1,epochs+1):
   order=torch.randperm(len(T),device=device);loss_sum=0;count=0
   for ix in order.split(config['batch']):
    x,y,z=T[ix].T;nt=z.clone();valid=torch.zeros_like(z,dtype=torch.bool)
    for _ in range(8):
     bad=~valid
     if not bad.any():break
     for j,pool in enumerate(pools):
      mask=bad & (typ_gpu[z]==j);n=int(mask.sum());
      if n:nt[mask]=pool[torch.randint(len(pool),(n,),device=device)]
     k=x*(R*N)+y*N+nt;pos=torch.searchsorted(keys,k);valid=(pos==len(keys)) | (keys[pos.clamp(max=len(keys)-1)]!=k)
    if not valid.any():continue
    x,y,z,nt=x[valid],y[valid],z[valid],nt[valid];loss=(F.softplus(-score(x,y,z))+F.softplus(score(x,y,nt))).mean();opt.zero_grad();loss.backward();opt.step();loss_sum+=float(loss.detach());count+=1
   print(model,dim,lr,'seed',seed,'epoch',epoch,'loss',loss_sum/max(count,1),flush=True)
   if tune:
    df,_,_=evaluate();v=tuple(df[c].mean() for c in ['ndcg@10','average_precision','mrr']);hist.append({'epoch':epoch,'ndcg@10':v[0],'average_precision':v[1],'mrr':v[2]});
    if best is None or v>best[0]:best=(v,epoch)
  return (best,hist) if tune else evaluate()
 for seed in ([0] if a.pilot else range(5)):
  df=splits[seed];assert len(df)==1363 and df.disease_index.is_unique and df.groupby('split_group').split.nunique().max()==1
  assert set(df.disease_index)==set(ids[np.unique(ind[:,1])]);sets={k:np.searchsorted(ids,df.loc[df.split==k,'disease_index'].to_numpy()) for k in ['train','validation','test']}
  for model in (['DistMult'] if a.pilot else ['DistMult','ComplEx']):
   out=O/('pilot' if a.pilot else 'final')/model/f'seed{seed}';out.mkdir(parents=True,exist_ok=True);done=out/'COMPLETED.json'
   if done.exists():
    old=json.loads(done.read_text());assert old['config']==config and all(sha(out/k)==v for k,v in old['hashes'].items());print('verified skip',out,flush=True);continue
   grid=config['grid'][:1] if a.pilot else config['grid'];best=None;history=[]
   for dim,lr in grid:
    b,hist=train(model,dim,lr,seed,np.r_[sets['validation'],sets['test']],sets['validation'],1 if a.pilot else config['epochs'],True);history.extend(dict(x,dimension=dim,lr=lr) for x in hist)
    if best is None or b[0]>best[0]:best=(b[0],b[1],dim,lr)
   if a.pilot:
    pd.DataFrame(history).to_csv(out/'validation_grid.csv',index=False);print('Pilot validation only:',best,flush=True);continue
   v,ep,dim,lr=best;res,scores,labels=train(model,dim,lr,seed,sets['test'],sets['test'],ep,False);res=res.merge(df[['disease_index','split_group']],on='disease_index',validate='one_to_one');res.to_csv(out/'per_disease.csv',index=False);pd.DataFrame(history).to_csv(out/'validation_grid.csv',index=False);np.savez_compressed(out/'scores.npz',scores=scores,labels=labels,disease_ids=ids[sets['test']],drug_ids=ids[drugs]);record={'config':config,'gpu':torch.cuda.get_device_name(0),'selected':{'dimension':dim,'lr':lr,'epoch':ep},'hashes':{f:sha(out/f) for f in ['per_disease.csv','validation_grid.csv','scores.npz']}};(out/'COMPLETED.tmp').write_text(json.dumps(record,indent=2));(out/'COMPLETED.tmp').replace(done);print(res.mean(numeric_only=True),flush=True)
 print('E12 PILOT PASSED' if a.pilot else 'E12 ALL RUNS COMPLETED',flush=True)
if __name__=='__main__':main()
