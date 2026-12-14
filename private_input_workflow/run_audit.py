"""Run the CPU audit from the package root without training any models."""
from pathlib import Path
import csv, hashlib, subprocess, sys
ROOT = Path(__file__).resolve().parent
with (ROOT/'SHA256SUMS.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        p = ROOT / row['path']
        with p.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != row['sha256']:
            raise RuntimeError(f'Checksum mismatch: {p}')
print('Input checksums verified', flush=True)
for script in ('test_tie_aware_metrics.py','verify_scores.py','phase1_audit.py','phase2_audit.py'):
    subprocess.run([sys.executable, str(ROOT/script)], cwd=ROOT, check=True)
print('All stored-result audit stages passed.', flush=True)
