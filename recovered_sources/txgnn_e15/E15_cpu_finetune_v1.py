"""E15 full-graph fine-tuning with validation-only selection and all-drug ranking."""
import argparse, hashlib, inspect, json, os, random, zipfile, io, time, resource, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import dgl
import importlib
import torch.nn.functional as F

H='d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823'
THER={'indication','contraindication','off-label use'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--seed',type=int,required=True,choices=range(5));p.add_argument("--pilot",action="store_true");a=p.parse_args();seed=a.seed
    D=Path(a.project); O=D/'txgnn_e15'/'pretrain_cpu_v1'/f'seed{seed}';O.mkdir(parents=True,exist_ok=True)
    device=torch.device('cpu'); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);dgl.seed(seed)
    mod=importlib.import_module('txgnn.TxGNN')
    # Preserve source for the final adapter, including the prototype scorer.
    source=inspect.getsource(mod.HeteroRGCN)
    modelmod=inspect.getmodule(mod.HeteroRGCN)
    assert (O/'model_source.txt').read_text()==inspect.getsource(modelmod), 'Model source mismatch'
    with zipfile.ZipFile(D/'PrimeKG_2021_Official_no_dup_kg.zip') as z:
        name=next(n for n in z.namelist() if n.endswith('no_dup_kg.csv'))
        h=hashlib.sha256()
        with z.open(name) as f:
            for block in iter(lambda:f.read(2**20),b''):h.update(block)
        assert h.hexdigest()==H
        with z.open(name) as f:
            df=pd.read_csv(f,usecols=['relation','x_index','y_index','x_type','y_type'])
    assert len(df)==4677488
    nodes=pd.concat([df[['x_index','x_type']].set_axis(['id','type'],axis=1),df[['y_index','y_type']].set_axis(['id','type'],axis=1)]).drop_duplicates()
    assert len(nodes)==123371 and nodes.id.is_unique
    ids={t:np.sort(x.id.to_numpy()) for t,x in nodes.groupby('type')}
    assert len(ids['drug'])==7957
    with zipfile.ZipFile(D/'BioData_Mining_Unified_Transfer_V2.zip') as z:
        raw=z.read(f'splits/disease_splits_seed{seed}.csv')
        split=pd.read_csv(io.BytesIO(raw))
    path=D/'leakage_sensitivity_v3'/'splits'/'0.80'/f'disease_splits_seed{seed}.csv'
    assert path.read_bytes()==raw
    assert split.groupby('split_group').split.nunique().max()==1
    held=split.loc[split.split!='train','disease_index'].to_numpy()
    mask=df.relation.isin(THER)&((df.x_type.eq('disease')&df.x_index.isin(held))|(df.y_type.eq('disease')&df.y_index.isin(held)))
    tr=df.loc[~mask].copy();print('Raw retained:',len(tr),'removed:',int(mask.sum()),flush=True)
    assert not (tr.relation.isin(THER)&((tr.x_type.eq('disease')&tr.x_index.isin(held))|(tr.y_type.eq('disease')&tr.y_index.isin(held)))).any()
    # Normalize heterogeneous directions, then add explicit inverse relations.
    # The positive phenotype relation occurs in both directions in the source.
    rev=tr.relation.eq('disease_phenotype_positive')&tr.x_type.eq('effect/phenotype')
    tr.loc[rev,['x_index','y_index']]=tr.loc[rev,['y_index','x_index']].to_numpy()
    tr.loc[rev,['x_type','y_type']]=tr.loc[rev,['y_type','x_type']].to_numpy()
    edges={}
    for (s,r,t),g in tr.groupby(['x_type','relation','y_type'],sort=True):
        x=np.searchsorted(ids[s],g.x_index.to_numpy()); y=np.searchsorted(ids[t],g.y_index.to_numpy())
        if s==t:
            pairs=np.unique(np.concatenate([np.column_stack([x,y]),np.column_stack([y,x])]),axis=0)
            edges[s,r,t]=(torch.from_numpy(pairs[:,0].copy()),torch.from_numpy(pairs[:,1].copy()))
        else:
            pairs=np.unique(np.column_stack([x,y]),axis=0)
            edges[s,r,t]=(torch.from_numpy(pairs[:,0].copy()),torch.from_numpy(pairs[:,1].copy()))
            edges[t,'rev_'+r,s]=(edges[s,r,t][1],edges[s,r,t][0])
    G=dgl.heterograph(edges,num_nodes_dict={t:len(v) for t,v in ids.items()})
    assert len(set(G.etypes))==len(G.etypes)
    for i,et in enumerate(G.canonical_etypes):G.edges[et].data['id']=torch.full((G.num_edges(et),),i,dtype=torch.long)
    for et in G.canonical_etypes:
        if et[1].removeprefix('rev_') in THER:
            u,v=G.edges(etype=et); d=u if et[0]=='disease' else v
            assert not np.isin(ids['disease'][d.numpy()],held).any()
    print('DGL nodes:',G.num_nodes(),'edges:',G.num_edges(),'types:',len(G.canonical_etypes),'leakage=0',flush=True)
    # Preserve canonical indication labels, in original global node IDs.
    f=df[df.relation.eq('indication')]
    ind=np.unique(np.column_stack([np.where(f.x_type.eq('drug'),f.x_index,f.y_index),np.where(f.x_type.eq('disease'),f.x_index,f.y_index)]),axis=0)
    assert len(ind)==9388 and len(np.unique(ind[:,1]))==1363
    del f,df,tr,edges,nodes
    gc.collect()
    G=mod.initialize_node_embedding(G,128)
    started=time.perf_counter()
    print('Initializing prototype model',flush=True)
    # Dedicated directory prevents reuse of prototype caches from other splits.
    cache=O/'prototype_cache';cache.mkdir(exist_ok=True)
    model=mod.HeteroRGCN(G,in_size=128,hidden_size=128,out_size=128,attention=False,proto=True,proto_num=5,sim_measure='all_nodes_profile',bert_measure='disease_name',agg_measure='rarity',num_walks=200,walk_mode='bit',path_length=2,split='complex_disease',data_folder=str(cache),exp_lambda=.7,device=device).to(device)
    print('Prototype model initialized; seconds:',round(time.perf_counter()-started,2),flush=True)
    import sys
    pretrained=O/'pretrain_checkpoint.pt'; marker=json.loads((O/'PRETRAINED.json').read_text())
    assert marker['seed']==seed and marker['seen']==marker['edges']==G.num_edges()
    assert marker['leakage_edges']==0 and marker['kg_sha256']==H and marker['split_sha256']==hashlib.sha256(raw).hexdigest()
    assert hashlib.sha256(pretrained.read_bytes()).hexdigest()==marker['checkpoint_sha256']
    state=torch.load(pretrained,map_location='cpu');model.load_state_dict(state['model'],strict=True)
    for nt in G.ntypes:
        assert G.nodes[nt].data['inp'].shape==state['input_features'][nt].shape
        G.nodes[nt].data['inp']=state['input_features'][nt]
    del state;gc.collect()
    print('PRETRAINED WEIGHTS AND INPUT FEATURES RESTORED',flush=True)
    out=D/'txgnn_e15'/'finetune_cpu_v1'/f'seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    # Same evaluator as the unified benchmark.
    with zipfile.ZipFile(D/'BioData_Mining_Unified_Transfer_V2.zip') as z:
        (out/'tie_aware_metrics.py').write_bytes(z.read('tie_aware_metrics.py'))
    sys.path.insert(0,str(out));from tie_aware_metrics import expected_metrics
    rels=list(model.pred.etypes_dd);assert all(e in G.canonical_etypes for e in rels)
    sizes={nt:G.num_nodes(nt) for nt in G.ntypes}
    pos=dgl.heterograph({e:G.edges(etype=e) for e in rels},num_nodes_dict=sizes)
    sampler=mod.Full_Graph_NegSampler(pos,1,'fix_dst',device)
    torch.manual_seed(seed+50000);torch.nn.init.xavier_uniform_(model.w_rels)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,'min',factor=.8)
    relation=('disease','rev_indication','drug')
    ndrugs=len(ids['drug']);assert ndrugs==7957
    def evaluate(part):
        model.eval(); rows=[];scores=[];labels=[]
        queries=split.loc[split.split==part,'disease_index'].to_numpy()
        with torch.no_grad():
            h=model(G,None,return_h=True)
            # Decode one disease at a time to bound memory; only the official reverse indication decoder.
            for q in queries:
                qi=int(np.searchsorted(ids['disease'],q));assert ids['disease'][qi]==q
                cg=dgl.heterograph({relation:(torch.full((ndrugs,),qi,dtype=torch.long),torch.arange(ndrugs))},num_nodes_dict=sizes)
                pred,_=model.pred(cg,G,{k:v.clone() for k,v in h.items()},False,mode='valid_pos' if part=='validation' else 'test_pos')
                s=pred[relation].detach().cpu().numpy().reshape(-1)
                y=np.isin(ids['drug'],ind[ind[:,1]==q,0]).astype(np.uint8)
                assert len(s)==ndrugs and np.isfinite(s).all()
                m=expected_metrics(y,s);m.update(disease_index=int(q),positive_count=int(y.sum()));rows.append(m);scores.append(s);labels.append(y)
        return pd.DataFrame(rows),np.stack(scores),np.stack(labels),queries
    config={'seed':seed,'pretrained_sha256':marker['checkpoint_sha256'],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'epochs':30,'min_epochs':10,'patience':5,'lr':.001,'selection':'validation NDCG@10, AP, MRR','direction':'rev_indication','refit':False}
    ckpt=out/'latest.pt';bestpath=out/'best.pt';history=[];best=None;best_state=None;start=1
    def save(obj,path):
        tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    done=out/'COMPLETED.json'
    if done.exists():
        record=json.loads(done.read_text());assert record['config']==config and all(sha(out/k)==v for k,v in record['hashes'].items());print('VERIFIED COMPLETED SEED',seed);return
    if ckpt.exists():
        st=torch.load(ckpt,map_location='cpu');assert st['config']==config
        model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);scheduler.load_state_dict(st['scheduler']);history=st['history'];best=st['best'];best_state=st['best_state'];start=st['epoch']+1;del st
        print('RESUME FINETUNING',start,flush=True)
    for epoch in range(start,2 if a.pilot else 31):
        if not a.pilot and best and epoch>10 and epoch-1-best[1]>=5:break
        torch.manual_seed(seed*100000+epoch+60000);random.seed(seed*100000+epoch+60000);np.random.seed(seed*100000+epoch+60000);dgl.seed(seed*100000+epoch+60000)
        tick=time.perf_counter();model.train();opt.zero_grad()
        neg=sampler(pos)
        pp,nn,_,_=model(G,neg,eval_pos_G=pos,pretrain_mode=False,mode='train')
        ps=torch.cat([pp[e].reshape(-1) for e in rels]);ns=torch.cat([nn[e].reshape(-1) for e in rels]);loss=F.binary_cross_entropy_with_logits(torch.cat([ps,ns]),torch.cat([torch.ones_like(ps),torch.zeros_like(ns)]));assert torch.isfinite(loss)
        loss.backward();opt.step();scheduler.step(float(loss.detach()));lv=float(loss.detach());del pp,nn,ps,ns,loss,neg;gc.collect()
        print('FINETUNE UPDATE PASSED',seed,epoch,'loss',lv,'seconds',time.perf_counter()-tick,flush=True)
        val,_,_,_=evaluate('validation');v=tuple(float(val[c].mean()) for c in ['ndcg@10','average_precision','mrr']);history.append(dict(epoch=epoch,loss=lv,ndcg_at_10=v[0],average_precision=v[1],mrr=v[2],seconds=time.perf_counter()-tick))
        if best is None or v>tuple(best[0]):
            best=(v,epoch);best_state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
        save(dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,best=best,best_state=best_state,epoch=epoch),ckpt)
        pd.DataFrame(history).to_csv(out/'validation_history.csv',index=False)
        print('VALIDATION',json.dumps(history[-1]),'peak RAM GiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,flush=True)
        if a.pilot:break
    if a.pilot:print('E15 FINETUNE PILOT PASSED; TEST NOT EVALUATED',flush=True);return
    assert best is not None
    assert best_state is not None;model.load_state_dict(best_state);save({'model':best_state,'epoch':best[1],'config':config},bestpath)
    result,scores,labels,queries=evaluate('test')
    with zipfile.ZipFile(D/'BioData_Mining_Unified_Transfer_V2.zip') as z:
        ref=np.load(io.BytesIO(z.read(f'results/OST_seed{seed}_scores.npz')))
        di={int(x):i for i,x in enumerate(queries)};dr={int(x):i for i,x in enumerate(ids['drug'])}
        assert set(di)==set(map(int,ref['disease_ids'])) and set(dr)==set(map(int,ref['drug_ids']))
        assert np.array_equal(labels[np.ix_([di[int(x)] for x in ref['disease_ids']],[dr[int(x)] for x in ref['drug_ids']])],ref['labels'])
    result=result.merge(split[['disease_index','split_group']],on='disease_index',validate='one_to_one');result.to_csv(out/'per_disease.csv',index=False)
    np.savez_compressed(out/'scores.npz',scores=scores,labels=labels,disease_ids=queries,drug_ids=ids['drug'])
    record={'config':config,'best_epoch':best[1],'validation_metrics':best[0],'hashes':{k:sha(out/k) for k in ['best.pt','per_disease.csv','scores.npz','validation_history.csv']}}
    tmp=done.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2));os.replace(tmp,done)
    print('E15 FINETUNE COMPLETE',seed,flush=True)
if __name__=='__main__':main()
