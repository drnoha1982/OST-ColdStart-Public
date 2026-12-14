from pathlib import Path
import hashlib, csv, sys, subprocess, zipfile, tempfile, os
R=Path(__file__).resolve().parent
with (R/'SHA256SUMS.csv').open(newline='') as f:
 for row in csv.DictReader(f):
  p=R/row['path']; h=hashlib.sha256()
  with p.open('rb') as g:
   for b in iter(lambda:g.read(2**20),b''):h.update(b)
  assert h.hexdigest()==row['sha256'], str(p)
print('Manifest checks passed',flush=True)
with tempfile.TemporaryDirectory() as tmp:
 with zipfile.ZipFile(R/'BioData_Mining_Unified_Transfer_V2.zip') as z:
  for n in ['test_tie_aware_metrics.py','tie_aware_metrics.py']:z.extract(n,tmp)
 subprocess.run([sys.executable,str(Path(tmp)/'test_tie_aware_metrics.py')],check=True)
for n in ['phase1_audit.py','phase2_audit.py']:
 subprocess.run([sys.executable,str(R/n)],check=True,cwd=R,env={**os.environ,'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2'})
print('Stored-result audit passed. This is not a complete retraining test.')
