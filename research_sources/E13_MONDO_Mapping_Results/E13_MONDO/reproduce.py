from pathlib import Path
import pandas as pd, zipfile, re, hashlib, json
from collections import defaultdict
P=Path('/mnt/data'); O=P/'E13_MONDO'; O.mkdir(exist_ok=True)
assert hashlib.sha256((P/'mondo.obo').read_bytes()).hexdigest()=='b5a3d848578694601dffb1c2866798d4f6f4b4a12c315030c4d4c62ffe4e7e22'
def read(z,n):
 with zipfile.ZipFile(P/(z+'.zip')) as f: return pd.read_csv(f.open(n),dtype=str).fillna('')
terms={}; aliases=defaultdict(set); replacements={}; xrefs=defaultdict(set)
for block in (P/'mondo.obo').read_text().split('\n[Term]\n')[1:]:
 block=block.split('\n[')[0]; lines=block.splitlines(); ids=[l[4:] for l in lines if l.startswith('id: MONDO:')];
 if not ids: continue
 t=ids[0]; obsolete='is_obsolete: true' in lines
 if obsolete:
  replacements[t]=[l.split()[1] for l in lines if l.startswith('replaced_by: ')]; continue
 terms[t]=1
 for l in lines:
  if l.startswith('alt_id: '): aliases[l.split()[1]].add(t)
  if l.startswith(('xref: UMLS:','xref: DOID:')) and 'source="MONDO:equivalentTo"' in l: xrefs[l.split()[1]].add(t)
def resolve(t,seen=None):
 if t in terms:return {t}
 if t in aliases:return aliases[t]
 seen=set() if seen is None else seen
 if t in seen:return set()
 return set().union(*(resolve(v,seen|{t}) for v in replacements.get(t,[])))
c=read('E13_Mapping_Audit','candidate_mapping_status.csv'); r=read('E13_External_Database','drugcentral_omop_relationship_doid_view.csv'); cw=read('E13_Candidate_Extraction','e13_model_candidate_crosswalk.csv'); p=read('E13_Candidate_Extraction','e13_novel_predictions_all.csv')
# Require unique equivalent target; conflicting or ambiguous crossrefs not promoted.
rows=[]; ext=[]
for a in r.itertuples(index=False):
 u=xrefs.get('UMLS:'+a.umls_cui,set()); d=xrefs.get(a.doid,set()); both=[s for s in (u,d) if s]; union=u|d
 status='unique' if len(union)==1 else ('ambiguous' if union else 'unmapped')
 ext.append((a.id,a.struct_id,a.relationship_name,a.concept_name,a.umls_cui,a.doid,status,'|'.join(sorted(union))))
 if status=='unique': rows.append((a.struct_id,next(iter(union)),a.relationship_name,a.id,a.concept_name,a.umls_cui,a.doid))
e=pd.DataFrame(rows,columns=['struct_id','mondo','relationship','external_row_id','concept_name','umls_cui','doid']); ex=pd.DataFrame(ext,columns=['external_row_id','struct_id','relationship','concept_name','umls_cui','doid','mapping_status','mondo_targets']); ex.to_csv(O/'external_mapping.csv',index=False)
idx=defaultdict(list)
for a in e.itertuples(index=False):idx[(a.struct_id,a.mondo)].append(a)
status=[]; evidence=[]
for a in c.itertuples(index=False):
 parts=a.disease_external_id.split('_'); resolved=[resolve('MONDO:'+v.zfill(7)) for v in parts]; targets=set().union(*resolved); full=all(len(s)==1 for s in resolved); scope='single' if a.disease_source=='MONDO' and len(parts)==1 else 'component'
 status.append((a.candidate_id,a.drug_mapping_status,scope,'full' if full else ('partial' if targets else 'unmapped'),'|'.join(sorted(targets))))
 if a.drug_mapping_status!='unique':continue
 for t in sorted(targets):
  for v in idx[(a.struct_id,t)]:evidence.append((a.candidate_id,scope,t,v.relationship,v.external_row_id,v.concept_name,v.umls_cui,v.doid))
s=pd.DataFrame(status,columns=['candidate_id','drug_mapping_status','scope','disease_mapping_status','mondo_targets']); s.to_csv(O/'candidate_mapping.csv',index=False)
h=pd.DataFrame(evidence,columns=['candidate_id','scope','mondo','relationship','external_row_id','concept_name','umls_cui','doid']).drop_duplicates(); h=h.merge(c[['candidate_id','drug_name','disease_name','drug_external_id','disease_external_id']],on='candidate_id');h.to_csv(O/'identifier_evidence.csv',index=False)
print('external',ex.mapping_status.value_counts());print('candidate',s.groupby(['scope','disease_mapping_status']).size());print('hits',h.groupby(['scope','relationship']).candidate_id.nunique())
m=cw[['model','candidate_id']].merge(h[['candidate_id','scope','relationship']].drop_duplicates(),on='candidate_id'); summary=m.groupby(['model','scope','relationship']).candidate_id.nunique().reset_index(name='unique_pairs');summary.to_csv(O/'model_summary.csv',index=False);print(summary.to_string(index=False))
# tie adjusted selection mass per original query, denominator fixed 10 or fewer positive novel candidates; abstentions retained separately
for col in ['novel_rank_best','novel_rank_worst']:p[col]=p[col].astype(int)
p['weight']=(10-p.novel_rank_best+1).clip(lower=0)/(p.novel_rank_worst-p.novel_rank_best+1);p['weight']=p.weight.clip(upper=1)
p=p.merge(c[['candidate_id','disease_index','drug_index']],on=['disease_index','drug_index'],validate='many_to_one'); out=[]
for model,g in p.groupby('model'):
 for scope in ['single','component']:
  for rel in ['indication','contraindication','off-label use']:
   ids=set(h.loc[(h.scope==scope)&(h.relationship==rel),'candidate_id']);out.append((model,scope,rel,g.weight.sum(),g.loc[g.candidate_id.isin(ids),'weight'].sum()))
pd.DataFrame(out,columns=['model','scope','relationship','total_selected_mass','matched_mass']).to_csv(O/'tie_weighted_summary.csv',index=False)
