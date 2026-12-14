import pandas as pd,zipfile,hashlib,re,unicodedata
from pathlib import Path
P=Path('/mnt/data'); O=P/'E13_Mapping_Audit';O.mkdir(exist_ok=True)
a=zipfile.ZipFile(P/'E13_External_Database.zip'); b=zipfile.ZipFile(P/'E13_Candidate_Extraction.zip')
assert a.testzip() is None and b.testzip() is None
read=lambda z,n:pd.read_csv(z.open(n),dtype=str,keep_default_na=False)
aud=read(a,'drugcentral_export_audit.csv');
for r in aud.itertuples():
 assert hashlib.sha256(a.read(r.file)).hexdigest()==r.sha256
 assert len(read(a,r.file))==int(r.rows)
c=read(b,'e13_blinded_candidate_inventory.csv'); assert len(c)==24979 and c.candidate_id.is_unique
ids=read(a,'drugcentral_identifier.csv');ids=ids[ids.id_type.eq('DRUGBANK_ID')][['identifier','struct_id','parent_match']].drop_duplicates();print('parent',ids.parent_match.value_counts().to_dict())
# restrict direct identifiers, treat multiple structures as ambiguous
ids=ids[ids.parent_match.isin(['','False','false','0'])]; ids=ids[['identifier','struct_id']].drop_duplicates();counts=ids.groupby('identifier').struct_id.nunique();direct=ids[ids.identifier.map(counts).eq(1)].rename(columns={'identifier':'drug_external_id'})
c=c.merge(direct,on='drug_external_id',how='left',validate='many_to_one');c['drug_mapping_status']=c.drug_external_id.map(counts).fillna(0).map(lambda x:'unique' if x==1 else 'ambiguous' if x>1 else 'unmapped')
rel=read(a,'drugcentral_omop_relationship.csv');print('relation',len(rel));
norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFKC',s).casefold()).strip()
# name matches are screening only; keep all evidence rows
c['name_key']=c.disease_name.map(norm)
rr=pd.concat([rel.assign(name_key=rel[col].map(norm),matched_field=col) for col in ['concept_name','snomed_full_name']]);rr=rr[rr.name_key.ne('')]
h=c[c.drug_mapping_status.eq('unique')].merge(rr,on=['struct_id','name_key'],how='inner');h=h.drop_duplicates(['candidate_id','id','matched_field']);h.to_csv(O/'lexical_screen_evidence.csv',index=False)
for typ in ['indication','contraindication','off-label use']:
 c[typ+'_name_screen']=c.candidate_id.isin(h.loc[h.relationship_name.eq(typ),'candidate_id'])
c.drop(columns='name_key').to_csv(O/'candidate_mapping_status.csv',index=False)
x=read(b,'e13_model_candidate_crosswalk.csv').merge(c[['candidate_id','drug_mapping_status','indication_name_screen','contraindication_name_screen','off-label use_name_screen']],on='candidate_id',validate='many_to_one');s=x.groupby('model').agg(pairs=('candidate_id','size'),unique_drug_mapping=('drug_mapping_status',lambda x:x.eq('unique').sum()),indication_screen=('indication_name_screen','sum'),contraindication_screen=('contraindication_name_screen','sum'),offlabel_screen=('off-label use_name_screen','sum'));s.to_csv(O/'model_screen_summary.csv');print(s.to_string());print('candidate statuses',c.drug_mapping_status.value_counts().to_dict());print('drug statuses',c.drop_duplicates('drug_external_id').drug_mapping_status.value_counts().to_dict());print('name counts',c[['indication_name_screen','contraindication_name_screen','off-label use_name_screen']].sum().to_dict());print('audit',aud[['table','rows']].to_string(index=False));print('both',sum(c.indication_name_screen & c.contraindication_name_screen));print('grouped hits',c.loc[c.indication_name_screen,'disease_source'].value_counts().to_dict())
(O/'README.txt').write_text('DrugBank direct unique mapping; ambiguous mappings not used. Exact normalized concept or SNOMED name matches are lexical screening only, not MONDO identifier equivalence, clinical confirmation or temporal evidence. No match is not negative evidence. Grouped disease names are not equivalent to all member concepts. DrugCentral is a PrimeKG source. Model counts are descriptive unique pair counts, not tie-weighted comparisons. All six exported CSV hashes and row counts checked.\n')
(O/'reproduce.py').write_text(Path(__file__).read_text())
with zipfile.ZipFile(P/'E13_Mapping_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in O.iterdir():z.write(f,f.name)
