# Original thesis benchmarks

These CSV files are the aggregate output of the final experiment batches used in the undergraduate thesis. Each value is retained as recorded by the original scripts. Times in the CSVs are in seconds, and recall and ranking scores are fractions.

| File | Original experiment |
|---|---|
| `vector_methods.csv` | `step13_run_20260412_203357` — method comparison |
| `hnsw_ef_search.csv` | Same run — query-time search parameter sweep |
| `hnsw_m.csv` | Same run — graph connectivity parameter sweep |
| `hnsw_ef_construction.csv` | Same run — index construction parameter sweep |
| `data_scale.csv` | Same run — corpus size sweep |
| `hybrid_methods.csv` | `hybrid_run_20260412_192916` — BM25, HNSW, and Hybrid |
| `bm25_validation.csv` | `bm25_validation_20260412_161603` — custom BM25 and Pyserini metrics |
| `bm25_consistency.csv` | Same run — document rank and overlap consistency |
| `hybrid_bm25_top_k.csv` | `hybrid_param_sweep_20260412_162528` — BM25 candidate sweep |
| `hybrid_hnsw_top_k.csv` | Same run — HNSW candidate sweep |
| `hybrid_rrf_k.csv` | Same run — RRF smoothing sweep |
| `hybrid_ef_search.csv` | Same run — query-time HNSW search sweep |

The [reproduction guide](../../docs/benchmarking.md) specifies dataset revision, parameter settings, and the evaluation protocol.
