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

The frozen input is the deduplicated original PrimeKG baseline distributed with PrimeKG-Plus: `no_dup_kg.csv`, source record https://doi.org/10.5281/zenodo.20796545. Expected SHA-256: `d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823`. Original PrimeKG: https://github.com/mims-harvard/PrimeKG. Obtain data under the applicable upstream terms. No raw graph, notebooks, model checkpoints or vendored TxGNN source are included in this repository tree. The separate [v1.0 benchmark release](https://github.com/drnoha1982/OST-ColdStart-Public/releases/tag/v1.0) contains the frozen evaluation inputs described below.

### Scope and limitations

The complete private review archive previously reproduced six metrics from 40 stored score matrices (8 models, 5 seeds; 10,736 disease-seed-model records) and 42 cluster-aware statistical comparisons. This public package does not reproduce these from individual predictions without the separate inputs. `private_input_workflow/` preserves reference audit scripts that require the complete original archive layout; they are not standalone entry points. `research_sources/` and `recovered_sources/` contain archived implementation scripts; their training dependencies, data paths and external inputs must be configured. Full retraining has not been independently verified. The separate [v1.0 benchmark release](https://github.com/drnoha1982/OST-ColdStart-Public/releases/tag/v1.0) contains `OST_Exact_Benchmark_Review.zip` (155,749,720 bytes, SHA-256 `5a8a1809ae7a718b8a709409fbc244406dafc7305feb04ea606e5915c651f98c`), including five exact split tables and manifests, five leakage-audit files, 40 frozen score/label matrices and 40 per-disease metric tables. Extract it, install its requirements and run `python verify_bundle.py` to verify stored-score results. This does not verify full historical neural training. See [Phase19_CPU](Phase19_CPU/README.md) for the separate raw-graph transfer replay and KRR comparator. Upstream terms continue to apply to source-derived fields; no blanket redistribution authorization has been established.

### Upstream implementations

PrimeKG: https://github.com/mims-harvard/PrimeKG

PrimeKG-Plus: https://github.com/DSDD-UCPH/PrimeKG-Plus

TxGNN: https://github.com/mims-harvard/TxGNN

GOATOOLS: https://github.com/tanghaibao/goatools

The vendored TxGNN/GOATOOLS tree is excluded; acquire upstream code separately under the applicable terms. Do not infer that all historical adaptation workflows can run against arbitrary upstream versions.

### Source data rights and attribution

PrimeKG software is MIT-licensed; the original graph is catalogued as CC0 (https://doi.org/10.7910/DVN/IXA7BM). PrimeKG-Plus lists CC0 for its integrated dataset while retaining upstream database terms (https://github.com/DSDD-UCPH/PrimeKG-Plus); cite its dataset record and manuscript (https://doi.org/10.64898/2026.07.14.738415). MONDO is CC BY 4.0 (https://github.com/monarch-initiative/mondo). DrugCentral, a source of therapeutic relations, is CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); cite https://doi.org/10.1093/nar/gkw993 and preserve applicable attribution and share-alike terms. DrugBank and UMLS retain their own terms. No new license is granted over third-party content, and this notice is not a determination of legal rights for each derived field. The raw upstream databases are not redistributed.
