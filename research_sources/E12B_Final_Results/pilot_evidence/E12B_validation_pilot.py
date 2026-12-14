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
 p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args();assert a.pilot,'This script is validation-only; use --pilot'
 D=Path(a.project); O=D/'additional_baselines_robustness_v1';O.mkdir(exist_ok=True); B=Path('/content/e12_work');B.mkdir(exist_ok=True,parents=True)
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
 def train(model,dim,lr,seed,held,queries,epochs,tune,kneg,balanced,logpath):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  keep=~(ther & (np.isin(h,held)|np.isin(t,held))); tr=triples[keep];assert not (np.isin(tr[:,1],np.flatnonzero(np.isin(rel_names,['indication','contraindication','off-label use']))) & (np.isin(tr[:,0],held)|np.isin(tr[:,2],held))).any()
  print('retained',len(tr),'removed',int((~keep).sum()),'leakage=0',flush=True)
  T=torch.tensor(tr,device=device);freq=torch.bincount(T[:,1],minlength=R).float();weights=freq.clamp_min(1).rsqrt();weights=weights/(weights*freq).sum()*freq.sum();keys=torch.sort(T[:,0]*(R*N)+T[:,1]*N+T[:,2]).values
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
    x,y,z=T[ix].T
    # Draw typed head/tail negatives; reject only triples observed in training.
    xx=x.repeat_interleave(kneg); yy=y.repeat_interleave(kneg); zz=z.repeat_interleave(kneg)
    corrupt_head=torch.rand(len(xx),device=device)<0.5
    orig=torch.where(corrupt_head,xx,zz); replacement=orig.clone()
    valid=torch.zeros_like(orig,dtype=torch.bool)
    for _ in range(8):
     bad=~valid
     if not bad.any():break
     for j,pool in enumerate(pools):
      mask=bad & (typ_gpu[orig]==j);n=int(mask.sum())
      if n:replacement[mask]=pool[torch.randint(len(pool),(n,),device=device)]
     nh=torch.where(corrupt_head,replacement,xx);nt=torch.where(corrupt_head,zz,replacement)
     key=nh*(R*N)+yy*N+nt;pos=torch.searchsorted(keys,key)
     valid=(pos==len(keys)) | (keys[pos.clamp(max=len(keys)-1)]!=key)
    if not valid.any():continue
    pw=weights[y] if balanced else torch.ones_like(y,dtype=torch.float32)
    nw=weights[yy[valid]] if balanced else torch.ones_like(yy[valid],dtype=torch.float32)
    loss=(F.softplus(-score(x,y,z))*pw).mean()+(F.softplus(score(nh[valid],yy[valid],nt[valid]))*nw).mean()
    opt.zero_grad();loss.backward();opt.step();loss_sum+=float(loss.detach());count+=1
   print(model,dim,lr,'seed',seed,'epoch',epoch,'loss',loss_sum/max(count,1),flush=True)
   if tune:
    df,_,_=evaluate();v=tuple(df[c].mean() for c in ['ndcg@10','average_precision','mrr']);hist.append({'epoch':epoch,'ndcg@10':v[0],'average_precision':v[1],'mrr':v[2]});
    if best is None or v>best[0]:best=(v,epoch)
    pd.DataFrame(hist).to_csv(logpath,index=False)
    if epoch>=10 and epoch-best[1]>=5:break
  return (best,hist) if tune else evaluate()
 # Seed-0 validation-only diagnostic. No test scoring or test-label selection.
 seed=0;df=splits[seed];assert len(df)==1363 and df.disease_index.is_unique and df.groupby('split_group').split.nunique().max()==1
 sets={k:np.searchsorted(ids,df.loc[df.split==k,'disease_index'].to_numpy()) for k in ['train','validation','test']}
 config.update({'grid':[[128,.001]],'epochs':30,'negative_count':[1,5],'patience':5,'minimum_epochs':10,'protocol':'validation-only seed0 head-tail ablation','regimens':[[1,False],[5,False],[5,True]]})
 rows=[]
 for model in ['DistMult','ComplEx']:
  for kneg,balanced in config['regimens']:
   out=O/'pilot'/model/f'neg{kneg}_weighted{int(balanced)}';out.mkdir(parents=True,exist_ok=True)
   done=out/'COMPLETED.json';logpath=out/'validation_history.csv'
   if done.exists():
    rec=json.loads(done.read_text());assert rec['config']==config and sha(logpath)==rec['history_sha256'];print('VERIFIED SKIP',out,flush=True)
   else:
    best,hist=train(model,128,.001,seed,np.r_[sets['validation'],sets['test']],sets['validation'],30,True,kneg,balanced,logpath)
    rec={'config':config,'model':model,'seed':seed,'negatives':kneg,'weighted':balanced,'best_epoch':best[1],'ndcg@10':best[0][0],'average_precision':best[0][1],'mrr':best[0][2],'history_sha256':sha(logpath),'gpu':torch.cuda.get_device_name(0)}
    tmp=out/'COMPLETED.tmp';tmp.write_text(json.dumps(rec,indent=2));tmp.replace(done)
   rows.append({k:v for k,v in rec.items() if k not in ['config','history_sha256']});pd.DataFrame(rows).to_csv(O/'pilot_summary.csv',index=False)
   print(rows[-1],flush=True)
 print('E12-B VALIDATION PILOT COMPLETED',flush=True)
if __name__=='__main__':main()
