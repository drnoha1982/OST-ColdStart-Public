from pathlib import Path
import argparse, zipfile, re, unicodedata, json, hashlib
import pandas as pd

def norm(s):
    return re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKD',str(s)).lower()).strip()
def read(z,n): return pd.read_csv(z.open(n))
def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(root/'E14_FDA_Source_Collection_V2.zip') as f, zipfile.ZipFile(root/'E13_External_Database.zip') as dc, zipfile.ZipFile(root/'E14_Feasibility_Closure.zip') as cl:
        events=read(f,'e14_fda_approval_events_v2.csv'); drugs=read(f,'primekg_inventory/drug_identifier_mapping.csv'); ids=read(dc,'drugcentral_identifier.csv'); syn=read(dc,'drugcentral_synonyms.csv')
        def closure(n): return read(cl,next(x for x in cl.namelist() if x.endswith('/'+n) or x==n))
        old=closure('original_pair_closure.csv'); remap=closure('unresolved_remapping_candidates.csv')
    assert len(events)==200 and len(old)==88 and len(remap)==31
    # Retrospective alias lookup only; not a feature used by any model.
    j=ids[ids.id_type.eq('DRUGBANK_ID')].merge(drugs,left_on='identifier',right_on='external_id').merge(syn,left_on='struct_id',right_on='id',suffixes=('_id','_syn'))
    a=pd.concat([drugs[['node_index','node_name']].assign(alias=lambda x:x.node_name,source='PrimeKG'),j[['node_index','node_name','name']].rename(columns={'name':'alias'}).assign(source='DrugCentral')],ignore_index=True)
    a['normalized']=a.alias.map(norm); a=a[a.normalized.str.len()>=4].drop_duplicates(['node_index','normalized','source'])
    lookup={k:g for k,g in a.groupby('normalized')}; rows=[]
    for e in events.itertuples():
        title=norm(e.approval_title); prefix=re.split(r'\bfor\b',title,maxsplit=1)[0]; tokens=prefix.split(); hits=set()
        for i in range(len(tokens)):
            for k in range(i+1,len(tokens)+1):
                phrase=' '.join(tokens[i:k]);
                if phrase in lookup: hits.add(phrase)
        for phrase in sorted(hits):
            for r in lookup[phrase].itertuples():
                rows.append(dict(event_id=e.event_id,drug_index=r.node_index,drug_name=r.node_name,alias=phrase,source=r.source,ambiguous_alias=lookup[phrase].node_index.nunique()>1,nested_alias=any(phrase!=h and (' '+phrase+' ') in (' '+h+' ') for h in hits),approval_title=e.approval_title,review_status='UNADJUDICATED'))
    h=pd.DataFrame(rows); h.to_csv(out/'alias_hits.csv',index=False)
    direct=set(map(tuple,h.loc[h.source.eq('PrimeKG'),['event_id','drug_index']].drop_duplicates().values)); allhits=set(map(tuple,h[['event_id','drug_index']].drop_duplicates().values)); added=allhits-direct
    h[h.apply(lambda r:(r.event_id,r.drug_index) in added,axis=1)].to_csv(out/'additional_alias_hits.csv',index=False)
    remap['final_eligibility']='UNRESOLVED'; remap.to_csv(out/'remapping_review_queue.csv',index=False)
    old.to_csv(out/'prior_pair_decisions.csv',index=False)
    # Never evaluate unresolved candidates or infer eligibility from absence of evidence.
    cols=['drug_index','disease_index','approval_date','official_url','historical_evidence_search','scope_review','eligibility']
    pd.DataFrame(columns=cols).to_csv(out/'frozen_eligible_pairs_TEMPLATE.csv',index=False)
    stats=dict(events=len(events),direct_name_event_drug_pairs=len(direct),alias_augmented_event_drug_pairs=len(allhits),additional_alias_event_drug_pairs=len(added),events_with_direct_name_hits=len({x[0] for x in direct}),events_with_alias_augmented_hits=len({x[0] for x in allhits}),original_pairs=len(old),remapping_records=len(remap),confirmed_eligible_pairs=0,model_scores_accessed=False,performance_status='NOT_ESTIMABLE_NO_FROZEN_ELIGIBLE_SET',cutoff_status='PUBLIC_RELEASE_PROXY_NOT_VERIFIED_SOURCE_FREEZE')
    (out/'audit.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
