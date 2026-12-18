# Phase 19 additional reproducibility and comparator tests
18 December 2026. This supplements, rather than replaces, the Phase 18 main benchmark.

## Run from graph and public release inputs
Obtain the exact original graph from the upstream source under applicable terms. Extract no_dup_kg.csv (SHA-256 d14f210e84dfe0333d51360340403e6f08cd47c3481d0edd86f217a984419823) and the public v1.0 OST_Exact_Benchmark_Review.zip (SHA-256 5a8a1809ae7a718b8a709409fbc244406dafc7305feb04ea606e5915c651f98c). Extract the nested BioData_Mining_Unified_Transfer_V2.zip to an input directory holding splits/ and results/. Clone the study repository and use the original transfer scripts in research_sources/BioData_Mining_Unified_Transfer_V2. Install the public archive requirements. This rerun used Python 3.12.16; dependency versions are recorded in results/environment.json.

From the repository root, with the additional scripts in Phase19_CPU:
```bash
export PYTHONPATH="$PWD/research_sources/BioData_Mining_Unified_Transfer_V2"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python "$PYTHONPATH/run_transfer.py" --kg /path/to/no_dup_kg.csv --splits /path/to/nested/splits --out transfer_replay
python Phase19_CPU/check_replays.py --reference /path/to/nested/results --recomputed transfer_replay --out replay_comparison.csv
python Phase19_CPU/kernel_ridge.py --cache transfer_replay/cache_d14f210e84df --splits /path/to/nested/splits --out krr
python Phase19_CPU/krr_cluster.py --krr krr --ost transfer_replay --cache transfer_replay/cache_d14f210e84df
```
For the standalone evidence archive, replace Phase19_CPU with code/. The KRR comparison is a separate exploratory revision-stage analysis, not a ninth entry in the original 42-contrast family. All five seeds and all candidates were retained. The closed-form solution is fully fitted for each grid point. Zero scores for drugs absent in training support and signed scores for other drugs are kept without clipping or fallback. Validation selection was NDCG@10, AP, MRR, then lower smoothing and penalty. Test fitting uses train plus validation.

## Actual rerun outcomes
15/15 transfer score arrays reproduced exactly from the checksum-matched raw graph. All IDs, candidate orders, labels and numeric scores were identical. The public audit and private supplementary stored-record audit ran successfully, including 40 stored matrices, 42 contrasts, 53,193 E10 and 151,050 E11 records. The raw-graph rerun concerns the three transfer baselines only, not neural training or E10/E11 score generation. The separate supervised KRR achieved NDCG@10 0.296684; OST 0.300184. Cluster-aware NDCG@10 difference 0.002553 (95% CI -0.020617 to 0.021853; Holm p=1.0000), so superiority was not established. KRR is not an official TxGNN reproduction. The remaining independent temporal validation issue is unchanged (zero certified future associations).

No new source-derived pair-level data or model scores are authorized for public deposit by this archive. The private archived workflow is separate and needs the authors' original review-input package. Check upstream terms.
