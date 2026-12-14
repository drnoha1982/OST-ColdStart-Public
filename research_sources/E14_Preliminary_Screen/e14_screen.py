import pandas as pd, zipfile, re, hashlib, unicodedata
from pathlib import Path
from collections import defaultdict
P=Path('/mnt/data'); out=P/'E14_Preliminary_Screen'; out.mkdir(exist_ok=True)
with zipfile.ZipFile(P/'E14_FDA_Source_Collection_V2.zip') as z:
 assert z.testzip() is None
 def read(n): return pd.read_csv(z.open(n),dtype=str)
 events=read('e14_fda_approval_events_v2.csv'); old=read('e14_fda_approval_events.csv'); drugs=read('primekg_inventory/drug_identifier_mapping.csv'); diseases=read('primekg_inventory/disease_identifier_mapping.csv'); known=read('primekg_inventory/all_known_therapeutic_pairs.csv'); audit=read('e14_2022_recovery_audit.csv')
 for r in audit.itertuples(): assert hashlib.sha256(z.read('raw_sources/'+r.file)).hexdigest()==r.sha256
 assert set(zip(old.approval_title,old.listing_date))<=set(zip(events.approval_title,events.listing_date))
 assert events.event_id.is_unique
 def norm(s): return ' '.join(re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKC',str(s)).lower()))
 def index(df):
  d=defaultdict(list)
  for r in df.itertuples():
   n=norm(r.node_name)
   if len(n)>=4: d[n].append(r)
  return d
 di=index(drugs); si=index(diseases)
 def matches(text,ix):
  text=' '+norm(text)+' '; found=[n for n in ix if ' '+n+' ' in text]; found=[n for n in found if not any(n!=m and ' '+n+' ' in ' '+m+' ' for m in found)]
  return [r for n in sorted(found) for r in ix[n]]
 k=set(zip(known.disease_index,known.drug_index)); rows=[]; pairs=[]
 for r in events.itertuples():
  parts=re.split(r'\bfor\b',r.approval_title,maxsplit=1,flags=re.I); a=parts[0]; b=parts[1] if len(parts)>1 else ''
  dm=matches(a,di); sm=matches(b,si)
  flag='manual_review'
  if re.search(r'safety announcement|safety labeling|new dosing regimen|biosimilar|subcutaneous injection|new interchangeable',r.approval_title,re.I): flag='likely_non_new_indication_review'
  rows.append(dict(event_id=r.event_id,drug_name_hits=' | '.join(x.node_name for x in dm),disease_name_hits=' | '.join(x.node_name for x in sm),drug_hits=len(dm),disease_hits=len(sm),screen_flag=flag))
  for x in dm:
   for y in sm:
    pairs.append(dict(event_id=r.event_id,drug_index=x.node_index,drug_id=x.external_id,drug_name=x.node_name,disease_index=y.node_index,disease_id=y.external_id,disease_name=y.node_name,disease_source=y.source,known_pair=(y.node_index,x.node_index) in k,screen_flag=flag,eligibility='UNADJUDICATED'))
 screening=events.merge(pd.DataFrame(rows),on='event_id'); p=pd.DataFrame(pairs).merge(events[['event_id','listing_date','approval_title','official_url']],on='event_id')
 screening.to_csv(out/'event_screen.csv',index=False); p.to_csv(out/'lexical_pair_candidates.csv',index=False)
 template=events.copy()
 for c in ['verified_approval_date','active_ingredient','drugbank_id','primekg_drug_index','target_disease','mondo_id','primekg_disease_index','approval_type','combination_therapy','biomarker_restriction','previous_approval_date','pre_cutoff_evidence','evidence_reference','eligibility_decision','exclusion_reason']: template[c]=''
 template.to_csv(out/'updated_adjudication_template.csv',index=False)
 print('drug',sum(screening.drug_hits>0),'disease',sum(screening.disease_hits>0),'both',sum((screening.drug_hits>0)&(screening.disease_hits>0)),'pairs',len(p),'known',sum(p.known_pair),'absent',sum(~p.known_pair),'absent unique',len(p.loc[~p.known_pair,['drug_index','disease_index']].drop_duplicates()),'flag',sum(screening.screen_flag!='manual_review'))
 print(p.loc[~p.known_pair,['event_id','drug_name','disease_name']].head(20).to_string(index=False))
 (out/'README.txt').write_text('Preliminary lexical screening only; not entity adjudication or a temporal benchmark. Exact normalized whole-phrase matching on title text before/after first for; nested names suppressed. No aliases, brand resolution, clinical scope or historical evidence adjudication. Missing match does not establish absence. Combination components and incidental disease mentions can be false matches. No model scores read. Original 159-event adjudication template has obsolete event IDs; use regenerated template. FDA listing dates are not verified approval dates. Coverage of all notifications not established. Historical snapshot hashes verified.\n')
with zipfile.ZipFile(P/'E14_Preliminary_Screen.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in out.iterdir(): z.write(f,f.name)
 z.write(P/'e14_screen.py','e14_screen.py')
