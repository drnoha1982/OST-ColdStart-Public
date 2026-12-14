"""TxGNN compatibility pilot. No test scores or test-based selection."""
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
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);a=p.parse_args()
    D=Path(a.project); O=D/'txgnn_e15'/'cpu_pilot_v3';O.mkdir(parents=True,exist_ok=True)
    device=torch.device('cpu'); torch.set_num_threads(2); torch.set_num_interop_threads(1)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);dgl.seed(0)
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
        raw=z.read('splits/disease_splits_seed0.csv')
        split=pd.read_csv(io.BytesIO(raw))
    path=D/'leakage_sensitivity_v3'/'splits'/'0.80'/'disease_splits_seed0.csv'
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
    cache=O/'seed0_cache';cache.mkdir(exist_ok=True)
    model=mod.HeteroRGCN(G,in_size=128,hidden_size=128,out_size=128,attention=False,proto=True,proto_num=5,sim_measure='all_nodes_profile',bert_measure='disease_name',agg_measure='rarity',num_walks=200,walk_mode='bit',path_length=2,split='complex_disease',data_folder=str(cache),exp_lambda=.7,device=device).to(device)
    print('Prototype model initialized; seconds:',round(time.perf_counter()-started,2),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    model.train()
    records=[]
    for batch_size in (512,1024,2048,4096):
        sampler=dgl.dataloading.MultiLayerFullNeighborSampler(2,prefetch_node_feats={ntype: ['inp'] for ntype in G.ntypes})
        sampler=dgl.dataloading.as_edge_prediction_sampler(sampler,negative_sampler=mod.Minibatch_NegSampler(G,1,'fix_dst'))
        # Random samples from every nonempty training relation. No held-out edges.
        selected={et:torch.randperm(G.num_edges(et))[:min(batch_size,G.num_edges(et))] for et in G.canonical_etypes if G.num_edges(et)>0}
        loader=dgl.dataloading.DataLoader(G,selected,sampler,batch_size=batch_size,shuffle=True,drop_last=False,num_workers=0)
        it=iter(loader)
        for step in range(min(3,len(loader))):
            tick=time.perf_counter()
            _,pos,neg,blocks=next(it)
            pred_pos,pred_neg,ps,ns=model.forward_minibatch(pos,neg,blocks,G,mode='train',pretrain_mode=True)
            scores=torch.cat([ps.reshape(-1),ns.reshape(-1)])
            labels=torch.cat([torch.ones_like(ps.reshape(-1)),torch.zeros_like(ns.reshape(-1))])
            loss=F.binary_cross_entropy(scores,labels);assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            rec={'batch_size':batch_size,'step':step,'seconds':time.perf_counter()-tick,'loss':float(loss.detach()),'peak_process_ram_GB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,'sampled_block_edges':[b.num_edges() for b in blocks]}
            records.append(rec);print(json.dumps(rec),flush=True)
            del pos,neg,blocks,ps,ns,scores,labels,loss,pred_pos,pred_neg,_
        del it,loader,selected
        gc.collect()
    result={'kg_sha256':H,'split_sha256':hashlib.sha256(raw).hexdigest(),'seed':0,'held_diseases':len(held),'masked_raw_edges':int(mask.sum()),'graph_nodes':G.num_nodes(),'graph_edges':G.num_edges(),'canonical_relations':len(G.canonical_etypes),'leakage_edges':0,'prototype_enabled':True,'device':'cpu','threads':2,'batches':records,'test_evaluated':False}
    (O/'pilot_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('E15 CPU PRETRAINING PILOT PASSED',flush=True)
if __name__=='__main__':main()
