import pandas as pd, pathlib, zipfile
p=pathlib.Path('/mnt/data/E13_Concordance_Audit'); out=pathlib.Path('/mnt/data/E13_Clinical_Review_V2'); out.mkdir(exist_ok=True)
d=pd.read_csv(p/'candidate_evidence_audit.csv'); updates={
'0000446':('conditional_regimen','FDA-approved combination includes dexamethasone; not standalone evidence.','https://www.fda.gov/drugs/cancer-approvals/fda-grants-accelerated-approval-darzalex-faspro-newly-diagnosed-light-chain-amyloidosis'),
'0002833':('conditional_regimen','HCC component only; bevacizumab with atezolizumab in previously untreated unresectable/metastatic HCC.','https://www.accessdata.fda.gov/scripts/opdlisting/oopd/detailedIndex.cfm?cfgridkey=619317'),
'0003129':('conditional_subtype','Advanced gastric or GEJ adenocarcinoma after prior chemotherapy.','https://www.accessdata.fda.gov/scripts/opdlisting/oopd/detailedIndex.cfm?cfgridkey=359711'),
'0003186':('label_supported','NCI lists Hodgkin lymphoma; disease stage and regimen restrictions remain.','https://www.cancer.gov/about-cancer/treatment/drugs/cyclophosphamide'),
'0003671':('conditional_subtype','DrugCentral match is CLL component, not ALL. Separate NCI source supports pediatric ALL; does not validate whole composite.','https://www.cancer.gov/about-cancer/treatment/drugs/cyclophosphamide'),
'0004935':('not_recommended','European insomnia guideline advises against antipsychotics for insomnia.','https://pubmed.ncbi.nlm.nih.gov/38016484/'),
'0005062':('label_supported','EMA Kineret indication includes familial Mediterranean fever; colchicine context applies.','https://www.ema.europa.eu/en/medicines/human/EPAR/kineret'),
'0005242':('conditional_subtype','IV golimumab indicated for active polyarticular JIA in patients aged 2 years and older; not all JIA or composite.','https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=9e260a47-55af-4c92-8d88-a86ccc767fff'),
'0005739':('limited_evidence','Isavuconazole is active moiety of isavuconazonium; guideline permits selected alternative use, not routine initial treatment.','https://pmc.ncbi.nlm.nih.gov/articles/PMC11526416/'),
'0006968':('label_supported','Rituximab has follicular lymphoma indications with treatment setting restrictions.','https://www.cancer.gov/about-cancer/treatment/drugs/rituximab'),
'0006969':('conditional_regimen','Previously treated adult FL in combination with rituximab.','https://www.accessdata.fda.gov/scripts/opdlisting/oopd/detailedIndex.cfm?cfgridkey=390813'),
'0007460':('clinical_study_support','Japanese phase 3 single-arm trial in active PG ulcers; not independent randomized confirmation.','https://pubmed.ncbi.nlm.nih.gov/32804433/'),
'0007829':('conditional_subtype','Endogenous hypercortisolemia in adult Cushing syndrome with surgical restrictions; not all adrenal hyperfunction.','https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=f3a5ec24-63c3-4d83-b1c0-6c550fbe7ae2'),
'0010954':('conditional_subtype','Susceptible fungal keratitis only; component match not whole composite.','https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=20ede08c-0d39-dc65-e063-6394a90aa3e0'),
'0014090':('conditional_guideline','Selected parenteral maintenance use in Crohn disease; recommendations vary and not all composite components.','https://www.guidelinecentral.com/guideline/4623548/'),
'0014115':('conditional_guideline','Guideline supports moderate-to-severe Crohn disease; not whole composite.','https://gi.org/guideline/management-of-crohns-disease-in-adults/'),
'0014121':('conditional_guideline','Oral budesonide MMX for induction in moderate UC; not general maintenance.','https://gi.org/journals-publications/ebgi/alkazzi_aug2025/'),
'0020910':('label_supported','Buccal miconazole for local adult oropharyngeal candidiasis.','https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=dc2427ff-e566-4b48-b289-9e51c011250a'),
'0023760':('label_supported','Adult relapsing forms including RRMS.','https://dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=cbf32b27-e63a-4544-9c1f-6564e82200e5&type=display'),
'0023894':('conditional_regimen','Metronidazole plus ceftriaxone is an alternative in selected cases; monotherapy not supported.','https://www.merckmanuals.com/en-ca/professional/pulmonary-disorders/lung-abscess/lung-abscess?media=hybrid'),
'0024244':('conditional_guideline','Consensus supports methotrexate for maintenance in generalized pustular psoriasis, not all pustular subtypes.','https://pmc.ncbi.nlm.nih.gov/articles/PMC11624156/'),
'0024255':('conditional_subtype','Japanese approval includes generalized pustular psoriasis; geography and subtype restricted.','https://onlinelibrary.wiley.com/doi/full/10.1111/1346-8138.16691')}
for k,v in updates.items():
 m=d.candidate_id.eq('E13_'+k); assert m.sum()==1; d.loc[m,['clinical_status','clinical_scope_note','evidence_url']]=v
assert len(d)==28 and not d.clinical_status.eq('pending_source_review').any()
d.to_csv(out/'candidate_evidence_review.csv',index=False)
x=pd.read_csv(p/'model_evidence_crosswalk.csv').drop(columns=['clinical_status','clinical_scope_note','evidence_url']).merge(d[['candidate_id','clinical_status','clinical_scope_note','evidence_url']],on='candidate_id',validate='many_to_one'); x.to_csv(out/'model_evidence_crosswalk.csv',index=False)
s=d.groupby('clinical_status').size().rename('unique_candidates'); s.to_csv(out/'status_counts.csv'); print(s)
t=x.groupby(['model','clinical_status']).candidate_id.nunique().unstack(fill_value=0); t.to_csv(out/'model_status_counts.csv'); print(t.to_string())
(out/'README.txt').write_text('Retrospective source-backed review of 28 database-concordant candidates only. Six previous source checks retained; 22 new checks. Single reviewer, no independent adjudication. Categories describe strength/scope of retrieved evidence, not clinical precision, efficacy or novel discovery. Composite matches do not establish all components. Cyclophosphamide ALL separately supported by NCI, original database match remains CLL. Isavuconazonium evidence indirect via active moiety. DrugCentral source overlap with PrimeKG. No test ranks modified. Existing tie-adjusted database rates unchanged. All sources accessed in review; no exhaustive literature search. No GPU used.\n')
with zipfile.ZipFile('/mnt/data/E13_Clinical_Review_V2.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in out.iterdir(): z.write(f,f.name)
 z.write('/mnt/data/e13_review_complete.py','reproduce.py')
with zipfile.ZipFile('/mnt/data/E13_Clinical_Review_V2.zip') as z: assert z.testzip() is None
