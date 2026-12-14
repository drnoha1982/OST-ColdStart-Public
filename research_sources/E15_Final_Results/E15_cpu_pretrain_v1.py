"""E15 full-edge pretraining, one epoch per seed. No validation or test scoring."""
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
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--seed',type=int,required=True,choices=range(5));a=p.parse_args();seed=a.seed
    D=Path(a.project); O=D/'txgnn_e15'/'pretrain_cpu_v1'/f'seed{seed}';O.mkdir(parents=True,exist_ok=True)
    device=torch.device('cpu'); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);dgl.seed(seed)
    mod=importlib.import_module('txgnn.TxGNN')
    # Preserve source for the final adapter, including the prototype scorer.
    source=inspect.getsource(mod.HeteroRGCN)
    modelmod=inspect.getmodule(mod.HeteroRGCN)
    (O/'model_source.txt').write_text(inspect.getsource(modelmod))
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
    del df,tr,edges,nodes
    gc.collect()
    G=mod.initialize_node_embedding(G,128)
    started=time.perf_counter()
    print('Initializing prototype model',flush=True)
    # Dedicated directory prevents reuse of prototype caches from other splits.
    cache=O/'prototype_cache';cache.mkdir(exist_ok=True)
    model=mod.HeteroRGCN(G,in_size=128,hidden_size=128,out_size=128,attention=False,proto=True,proto_num=5,sim_measure='all_nodes_profile',bert_measure='disease_name',agg_measure='rarity',num_walks=200,walk_mode='bit',path_length=2,split='complex_disease',data_folder=str(cache),exp_lambda=.7,device=device).to(device)
    print('Prototype model initialized; seconds:',round(time.perf_counter()-started,2),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    model.train()
    # Global shuffled schedule, without replacement, across all relations.
    # Every chunk contains at most 100 batches. Resume from chunk boundaries.
    batch_size=4096; chunk_size=batch_size*100
    etypes=list(G.canonical_etypes)
    offsets=np.r_[0,np.cumsum([G.num_edges(et) for et in etypes])]
    total=int(offsets[-1]); order=np.random.default_rng(seed).permutation(total)
    chunks=(total+chunk_size-1)//chunk_size
    meta={'kg_sha256':H,'split_sha256':hashlib.sha256(raw).hexdigest(),
          'seed':seed,'batch_size':batch_size,'chunk_size':chunk_size,
          'edges':total,'nodes':G.num_nodes(),'relations':len(etypes),
          'held_diseases':len(held),'masked_raw_edges':int(mask.sum()),
          'leakage_edges':0,'prototype_enabled':True,'epochs':1,
          'learning_rate':.001,'torch':torch.__version__,'dgl':dgl.__version__,
          'device':str(device),'test_evaluated':False,
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    ckpt=O/'pretrain_checkpoint.pt'; start=0; seen=0; steps=0
    if ckpt.exists():
        state=torch.load(ckpt,map_location='cpu')
        assert state['meta']==meta, 'Checkpoint configuration mismatch'
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        for nt in G.ntypes:G.nodes[nt].data['inp']=state['input_features'][nt]
        start=state['next_chunk'];seen=state['seen'];steps=state['steps']
        del state;gc.collect()
        assert seen==min(start*chunk_size,total)
        print('RESUMING',start,'of',chunks,'edges seen',seen,flush=True)
    sampler=dgl.dataloading.MultiLayerFullNeighborSampler(2,prefetch_node_feats={nt:['inp'] for nt in G.ntypes})
    sampler=dgl.dataloading.as_edge_prediction_sampler(sampler,negative_sampler=mod.Minibatch_NegSampler(G,1,'fix_dst'))
    for chunk in range(start,chunks):
        tick=time.perf_counter(); chunk_seed=seed*100000+chunk+10000
        random.seed(chunk_seed);np.random.seed(chunk_seed);torch.manual_seed(chunk_seed);dgl.seed(chunk_seed)
        part=order[chunk*chunk_size:min((chunk+1)*chunk_size,total)]
        types=np.searchsorted(offsets[1:],part,side='right')
        selected={et:torch.from_numpy((part[types==i]-offsets[i]).copy()) for i,et in enumerate(etypes) if np.any(types==i)}
        loader=dgl.dataloading.DataLoader(G,selected,sampler,batch_size=batch_size,shuffle=True,drop_last=False,num_workers=0)
        local_seen=0; losses=[]
        for _,pos,neg,blocks in loader:
            pred_pos,pred_neg,ps,ns=model.forward_minibatch(pos,neg,blocks,G,mode='train',pretrain_mode=True)
            scores=torch.cat([ps.reshape(-1),ns.reshape(-1)])
            labels=torch.cat([torch.ones_like(ps.reshape(-1)),torch.zeros_like(ns.reshape(-1))])
            loss=F.binary_cross_entropy(scores,labels);assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            local_seen+=pos.num_edges();steps+=1;losses.append(float(loss.detach()))
            if steps%20==0:print('seed',seed,'batch',steps,'edges',seen+local_seen,'/',total,'loss',losses[-1],flush=True)
            del pos,neg,blocks,ps,ns,scores,labels,loss,pred_pos,pred_neg,_
        assert local_seen==len(part),(local_seen,len(part))
        seen+=local_seen
        del loader,selected;gc.collect()
        state={'meta':meta,'model':model.state_dict(),'optimizer':opt.state_dict(),
               'input_features':{nt:G.nodes[nt].data['inp'] for nt in G.ntypes},
               'next_chunk':chunk+1,'seen':seen,'steps':steps}
        tmp=ckpt.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,ckpt);del state
        print(json.dumps({'seed':seed,'checkpoint':chunk+1,'chunks':chunks,'seen':seen,'steps':steps,'mean_loss':float(np.mean(losses)),'seconds':time.perf_counter()-tick,'peak_process_ram_GB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2}),flush=True)
    assert seen==total
    done=dict(meta,seen=seen,steps=steps,checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
    tmp=O/'PRETRAINED.tmp';tmp.write_text(json.dumps(done,indent=2));os.replace(tmp,O/'PRETRAINED.json')
    print('E15 PRETRAINING COMPLETE SEED',seed,flush=True)
if __name__=='__main__':main()
