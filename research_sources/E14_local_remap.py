from pathlib import Path
import pandas as pd, zipfile, re, hashlib, ast
from collections import defaultdict
P=Path(__file__).resolve().parent
O=P/'E14_Remapping_Local'; O.mkdir(exist_ok=True)
source=zipfile.ZipFile(P/'E14_FDA_Source_Collection_V2.zip'); e11=zipfile.ZipFile(P/'E11_Complete_Results_V4.zip'); e12=zipfile.ZipFile(P/'E12_Complete_Results_V5.zip')
import json
assert hashlib.sha256((P/'mondo.obo').read_bytes()).hexdigest()==json.loads(e11.read('mondo_manifest.json'))['sha256']
queries=next(ast.literal_eval(n.value) for n in ast.parse((P/'E14_V4_Remapping_Audit.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='queries' for t in n.targets))
def norm(s): return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
terms={}; aliases=defaultdict(list); alt={}
for block in (P/'mondo.obo').read_text().split('\n[Term]\n')[1:]:
 lines=block.splitlines(); fields=defaultdict(list)
 for l in lines:
  if ': ' in l:
   k,v=l.split(': ',1); fields[k].append(v)
 if not fields['id'] or not fields['name'] or 'true' in fields['is_obsolete']: continue
 mid=fields['id'][0]; name=fields['name'][0]; terms[mid]=name; aliases[norm(name)].append((mid,'EXACT_LABEL'))
 for s in fields['synonym']:
  m=re.match(r'"(.*?)" EXACT\b',s)
  if m: aliases[norm(m[1])].append((mid,'EXACT_SYNONYM'))
 for a in fields['alt_id']: alt[a]=mid
inventory=pd.read_csv(source.open('primekg_inventory/disease_identifier_mapping.csv'),dtype=str); byid=defaultdict(list)
for r in inventory.itertuples():
 if not r.source.startswith('MONDO'): continue
 ids=[alt.get('MONDO:'+x.zfill(7),'MONDO:'+x.zfill(7)) for x in r.external_id.split('_') if x.isdigit()]
 for mid in set(ids): byid[mid].append((r.node_index,r.node_name,len(ids),r.external_id))
known=set(map(tuple,pd.read_csv(source.open('primekg_inventory/all_known_therapeutic_pairs.csv'),dtype=str).values)); seeds=defaultdict(list)
for s in range(5):
 d=pd.read_csv(e12.open(f'splits/disease_splits_seed{s}.csv'),dtype=str)
 for idx in d.loc[d.split=='test','disease_index']: seeds[idx].append(s)
base=pd.concat([pd.read_csv(P/'E14_Historical_Audit_V4'/f,dtype=str) for f in ['E14_current_mapping_rejected_v4.csv','E14_subtype_remap_required_v4.csv']]); assert len(base)==14
rows=[]
for r in base.itertuples():
 for target in queries[r.event_id]:
  hits=dict(aliases[norm(target)])
  # exact label takes precedence if both match
  for mid,typ in aliases[norm(target)]:
   if typ=='EXACT_LABEL': hits[mid]=typ
  for mid,typ in hits.items() or [('', 'NO_EXACT_MATCH')]:
   for idx,name,count,ext in byid.get(mid,[]) or [('', '',0,'')]:
    rows.append(dict(event_id=r.event_id,drug_index=r.drug_index,drug_name=r.drug_name,original_disease_index=r.disease_index,target_disease_term=target,mondo_id=mid,mondo_name=terms.get(mid,''),match_type=typ,primekg_disease_index=idx,primekg_disease_name=name,primekg_external_id=ext,component_count=count,known_therapeutic_pair=(idx,r.drug_index) in known if idx else '',test_seeds=';'.join(map(str,seeds[idx])),review_decision='MANUAL_SCOPE_REVIEW' if idx and count==1 else 'GROUPED_NODE_REVIEW' if idx else 'NO_EXACT_PRIMEKG_NODE'))
df=pd.DataFrame(rows); df.to_csv(O/'E14_Mondo_Remapping_Candidates.csv',index=False)
print(df[['event_id','drug_name','target_disease_term','mondo_id','primekg_disease_index','component_count','known_therapeutic_pair','test_seeds']].to_string(index=False)); print('rows',len(df),'events',df.event_id.nunique(),'mapped',df.primekg_disease_index.ne('').sum()); print(df.review_decision.value_counts())
