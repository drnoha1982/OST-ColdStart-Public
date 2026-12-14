import pandas as pd, zipfile
from pathlib import Path
p=Path('/mnt/data'); out=p/'E13_Concordance_Audit'; out.mkdir(exist_ok=True)
z=zipfile.ZipFile(p/'E13_Candidate_Extraction.zip'); assert z.testzip() is None
cross=pd.read_csv(z.open('e13_model_candidate_crosswalk.csv')); pred=pd.read_csv(z.open('e13_novel_predictions_all.csv')); ev=pd.read_csv(p/'E13_MONDO/identifier_evidence.csv'); mapping=pd.read_csv(p/'E13_MONDO/candidate_mapping.csv')
assert len(pred)==48871 and cross.candidate_id.nunique()==24979 and len(ev)==28 and ev.candidate_id.is_unique
refs={
'E13_0003099':('conditional_regimen','Trifluridine is indicated in fixed combination with tipiracil for previously treated metastatic gastric cancer.','https://dailymed.awsprod.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=f5beed22-d71d-4c0d-8dca-2c7317d65d85&type=display'),
'E13_0003132':('conditional_regimen','Tipiracil is a component of the indicated fixed combination, not a standalone gastric cancer indication.','https://dailymed.awsprod.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=f5beed22-d71d-4c0d-8dca-2c7317d65d85&type=display'),
'E13_0003663':('scope_mismatch','Retrieved label supports CLL/SLL, not the displayed acute lymphoblastic leukemia node.','https://dailymed-us-east-1.awsprod.nlm.nih.gov/dailymed/drugInfo.cfm?setid=b1409184-3267-4d8c-8f17-4e01f69828b1'),
'E13_0003687':('scope_mismatch','Retrieved FDA approval supports CLL/SLL, not the displayed acute lymphoblastic leukemia node.','https://www.fda.gov/drugs/cancer-approvals/fda-approves-zanubrutinib-chronic-lymphocytic-leukemia-or-small-lymphocytic-lymphoma'),
'E13_0009017':('conditional_subtype','Retrieved source supports partial onset seizures, not all epilepsy.','https://medlineplus.gov/druginfo/meds/a620021.html'),
'E13_0023756':('label_supported','Retrieved label includes relapsing-remitting multiple sclerosis in adults.','https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=93ce2fab-edfb-4804-8074-963071de51e4')}
ev[['clinical_status','clinical_scope_note','evidence_url']]=[refs.get(i,('pending_source_review','','')) for i in ev.candidate_id]
ev.to_csv(out/'candidate_evidence_audit.csv',index=False)
joined=cross.merge(ev,on='candidate_id',suffixes=('','_evidence')); joined.to_csv(out/'model_evidence_crosswalk.csv',index=False)
joined.groupby(['model','clinical_status']).candidate_id.nunique().rename('unique_pairs').reset_index().to_csv(out/'clinical_review_summary.csv',index=False)
summary=cross.groupby('model').candidate_id.nunique().rename('unique_predictions').to_frame(); counts=joined.groupby(['model','scope','relationship']).candidate_id.nunique().unstack(['scope','relationship'],fill_value=0); counts.to_csv(out/'database_match_counts.csv'); tie=pd.read_csv(p/'E13_MONDO/tie_weighted_summary.csv'); tie['match_rate_percent']=100*tie.matched_mass/tie.total_selected_mass; tie.to_csv(out/'tie_adjusted_rates.csv',index=False)
(out/'README.txt').write_text('E13 database concordance audit. DrugCentral overlaps PrimeKG source lineage (https://doi.org/10.1038/s41597-023-01960-3). Not independent prospective or clinical validation. Six candidate records have source-backed scope checks in this package; remaining 22 are pending, not negatives. Clinical scope checks are single-reviewer and not exhaustive. No treatment recommendation. Tie-adjusted rates use archived mass summaries, not newly reconstructed weights. Candidate extraction covers three models only. No claim of clinical precision or novelty in the literature.\n')
import shutil
shutil.copy(__file__,out/'reproduce.py'); shutil.make_archive(str(out),'zip',out)
print(ev.clinical_status.value_counts()); print(joined.groupby(['model','clinical_status']).size()); print('fully mapped',mapping.disease_mapping_status.value_counts()); print(out.with_suffix('.zip'))
