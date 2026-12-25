# Reproducing the benchmarks

The aggregate statistics in [`benchmarks/medical_retrieval/`](../benchmarks/medical_retrieval/) came from the original thesis experiments completed on April 12, 2026. They are preserved as CSVs for inspection. Follow the commands below from the repository root to generate new local runs.

## Dataset and environment

| Item | Configuration |
|---|---|
| Dataset | [mteb/MedicalRetrieval](https://huggingface.co/datasets/mteb/MedicalRetrieval) |
| Dataset revision | `bc05e883de33f26fb745fe57092796ceb65a48bb` |
| Split | `dev` |
| Original corpus | 100,999 documents |
| Preprocessed corpus | 114,292 chunks |
| Queries and qrels | 1,000 queries, 1,000 relevance records |
| Chunking | 220 characters max, 40-character overlap |
| Embeddings | [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5), 512 dimensions |
| Original machine | AMD Ryzen 7, 16 GB RAM, Windows 10 |
| Python | 3.12.3 |

The original project environment included NumPy 2.4.4, hnswlib 0.8.0, sentence-transformers 5.3.0, PyTorch 2.11.0, PyArrow 23.0.1, and Pyserini 1.6.0. These versions document the environment associated with the project. A new environment can produce different performance and ranking numbers.

```bash
python -m pip install -e '.[benchmark]'
python scripts/run_preprocess.py
python scripts/run_vectorize.py --device cpu
```

Use `--device cuda` for vectorization on a supported GPU system. The preprocessing script downloads the pinned parquet files. Its `--skip-download` option accepts already downloaded `corpus.parquet`, `queries.parquet`, and `qrels.parquet` files in the raw dataset directory. Models and dataset files come from their upstream distributors.

## Evaluation protocol

The system benchmark uses the first 100 query IDs from the fixed relevant-document mapping, and the vector benchmark uses 20. A query has one relevant-document record in the evaluation mapping. The scripts report Recall@1, Recall@5, and Recall@10 as the fraction of queries where the relevant document appears within the cutoff. The system runner deduplicates candidate document IDs in rank order before computing recall, MRR@10, and nDCG@10. The vector runner checks document IDs in the returned ranked chunk list. Thus, comparisons are made within each benchmark table.

Query latency is measured inside each retriever using precomputed query embeddings. Embedding generation, dataset preprocessing, web serving, and index construction have their own timing boundaries. The hybrid timing includes both retrieval branches and their rank fusion. New timings vary with system load, caching, thread scheduling, and hardware.

## 1. Compare BM25, HNSW, and Hybrid

```bash
python scripts/run_hybrid_experiments.py --query-limit 100 --top-k 10 --hybrid-bm25-top-k 20 --hybrid-hnsw-top-k 100 --hybrid-rrf-k 40 --hybrid-bm25-weight 1.0 --hybrid-hnsw-weight 2.0 --hybrid-hnsw-anchor-k 4 --M 16 --ef-construction 200 --ef-search 200
```

The thesis configuration uses BM25 `k1=1.5`, `b=0.75`, `zh_bigram_ascii_v1` tokenization, HNSW cosine distance, `M=16`, `efConstruction=200`, and `efSearch=200`. Hybrid retrieves 20 BM25 chunks and 100 HNSW chunks, with RRF smoothing 40, weights 1 and 2, and four HNSW-anchored documents.

Output appears in `experiments/hybrid_retrieval/hybrid_run_<timestamp>/` and includes configuration, per-query results, aggregate CSV, and raw result JSON.

## 2. Compare vector-retrieval algorithms

```bash
python scripts/build_cpp.py
python scripts/run_formal_algorithm_experiments.py --query-limit 20 --top-k 10 --M 16 --ef-construction 200 --ef-search 200 --max-degree 8 --build-ef 32 --search-ef 32
```

The formal runner compares exhaustive search, HNSW, and single-layer graph ANN, then performs parameter sweeps for HNSW `efSearch`, `M`, and `efConstruction`, plus corpus sizes of 5,000, 20,000, 50,000, and 114,292 chunks. Its `--skip-*` options allow independent sections to be rerun. Results are written under `experiments/formal_algorithm/step13_run_<timestamp>/`.

## 3. Validate the custom BM25 implementation

Pyserini 1.6.0 requires a working Java 21 environment for this project. Install the validation extra and make the appropriate JDK available through `JAVA_HOME` and `PATH`.

```bash
python -m pip install -e '.[benchmark,validation]'
java -version
python scripts/run_bm25_validation.py --query-limit 100 --top-k 10
```

Both implementations use the same pre-tokenized corpus and BM25 parameters. The thesis run returned identical Recall@1, Recall@5, and Recall@10 between the implementations. Its relevant-document rank matched on 99% of queries. Detailed rank consistency and latency are available in the supplied CSVs. The validation runner stores local Lucene artifacts under `data/` and produces results in `experiments/bm25_validation/`.

## 4. Scan hybrid parameters

```bash
python scripts/run_hybrid_param_sweep.py --query-limit 30 --top-k 10
```

This runner scans BM25 and HNSW candidate counts, RRF smoothing, and HNSW `efSearch`. Run `python scripts/run_hybrid_param_sweep.py --help` to select individual sweep values and base parameters. Sweep outputs live under `experiments/hybrid_param_sweep/`.

## 5. Inspect the original aggregate results

The data in `benchmarks/medical_retrieval/` is an aggregate-only record of the original thesis results, including the exact method-comparison and HNSW sweep summaries. Reproduced locally generated runs feed the original static and live demo interfaces. Dataset text, query artifacts, vector stores, indexes, and per-query raw result files are produced locally by the pipeline.
