# Leakage-Controlled Disease-Level Therapeutic Cold-Start Drug Repurposing Using Ontology-Smoothed Biomedical Context Transfer

## Code and aggregate-results repository

This repository contains all 89 files of the selected public code and aggregate-results package, including the study implementation sources, tie-aware evaluator, aggregate tables and source manifest. It is not the complete private reproducibility archive. Published at the corresponding author's request; upstream rights remain applicable. No blanket license for third-party material is asserted.

### Quick check

Use Python 3.13 and install `requirements.txt`. Run:

```bash
python -m pip install -r requirements.txt
python test_tie_aware_metrics.py
python check_aggregate_results.py
```

The local public package passed all five exhaustive permutation cases and the aggregate consistency check (40 stored rows, eight models, five seeds, six metrics). The latter checks archived per-seed aggregate rows against the study summary, not individual predictions or model training. `SOURCE_MANIFEST.csv` records SHA-256 digests of the selected source-derived files.

### Data

The frozen input is the deduplicated original PrimeKG baseline distributed with PrimeKG-Plus: `no_dup_kg.csv`, source record https://doi.org/10.5281/zenodo.20796545. Expected SHA-256: `d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823`. Original PrimeKG: https://github.com/mims-harvard/PrimeKG. Obtain data under the applicable upstream terms. No raw graph, split manifests, label arrays, prediction matrices, notebooks, model checkpoints or vendored TxGNN source are included here.

### Scope and limitations

The complete private review archive previously reproduced six metrics from 40 stored score matrices (8 models, 5 seeds; 10,736 disease-seed-model records) and 42 cluster-aware statistical comparisons. This public package does not reproduce these from individual predictions without the separate inputs. `private_input_workflow/` preserves reference audit scripts that require the complete original archive layout; they are not standalone entry points. `research_sources/` and `recovered_sources/` contain archived implementation scripts; their training dependencies, data paths and external inputs must be configured. Full retraining has not been independently verified. The exact split manifests and frozen scores/labels remain withheld pending redistribution review. The editor must be informed of this limitation; this release alone does not fulfill a request for public access to those artifacts.

### Upstream implementations

PrimeKG: https://github.com/mims-harvard/PrimeKG

PrimeKG-Plus: https://github.com/DSDD-UCPH/PrimeKG-Plus

TxGNN: https://github.com/mims-harvard/TxGNN

GOATOOLS: https://github.com/tanghaibao/goatools

The vendored TxGNN/GOATOOLS tree is excluded; acquire upstream code separately under the applicable terms. Do not infer that all historical adaptation workflows can run against arbitrary upstream versions.
