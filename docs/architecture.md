# Architecture

The project compares multiple retrieval strategies using shared data artifacts, query entry points, and evaluation scripts. The Python package lives in `src/hnsw_retrieval/`, with a separate C++17 implementation for two vector-search baselines.

## Modules

| Module | Responsibility |
|---|---|
| [`preprocess.py`](../src/hnsw_retrieval/preprocess.py) | Clean, split, and chunk source documents |
| [`medical_retrieval.py`](../src/hnsw_retrieval/medical_retrieval.py) | Download a pinned MedicalRetrieval dataset and generate input records |
| [`embedding.py`](../src/hnsw_retrieval/embedding.py) | Deterministic hashing or Sentence Transformers embeddings, `.npy` vectors and metadata |
| [`bm25_search.py`](../src/hnsw_retrieval/bm25_search.py) | Chinese/ASCII tokenization, inverted index storage, BM25 scoring |
| [`hnsw_search.py`](../src/hnsw_retrieval/hnsw_search.py) | HNSW index construction and batch/single-query search via `hnswlib` |
| [`hybrid_search.py`](../src/hnsw_retrieval/hybrid_search.py) | Document-level weighted RRF and rank provenance |
| [`local_rag.py`](../src/hnsw_retrieval/local_rag.py) | Optional local language-model generation with retrieval context |
| [`cpp/`](../cpp/) | Native brute-force cosine search and single-layer graph ANN |

## Generated data artifacts

For the formal dataset, files are generated in `data/processed/medical_retrieval/`.

```text
medical_retrieval/
├── corpus_chunks.jsonl      # Chunk text, title, doc_id, chunk_id and source metadata
├── queries.jsonl            # query_id and query text
├── qrels.jsonl              # query_id, doc_id and relevance score
├── preprocess_stats.json
├── bm25_store/
│   ├── bm25_manifest.json
│   ├── bm25_doc_store.jsonl
│   └── bm25_index.pkl
└── vector_store/
    ├── corpus_embeddings.npy
    ├── corpus_metadata.jsonl
    ├── query_embeddings.npy
    ├── query_metadata.jsonl
    └── vector_manifest.json
```

`vector_row_id` aligns a metadata row with its corresponding float32 embedding. Query IDs are shared across lexical, vector, and hybrid paths. Each retrieval hit carries a `doc_id`, `chunk_id`, title, source, and original text. Use the locally generated BM25 pickle index or rebuild it with the CLI's `--rebuild-bm25-index` option.

## Hybrid ranking

1. Retrieve lexical candidates using BM25 and vector candidates using HNSW.
2. Aggregate the candidates by `doc_id` and keep their branch-specific ranks and supporting chunks.
3. Apply weighted reciprocal rank fusion. Each retrieved chunk contributes its branch weight divided by the sum of the RRF smoothing parameter and the chunk's rank. Contributions are summed for each document.
4. Preserve the first configured HNSW documents, then sort the remaining fused candidates.
5. Return document-ranked results with the original representative chunk, branch scores, ranks, and support counts.

The implementation uses rank-based fusion because BM25 scores and cosine similarity have different scales. The benchmark uses a weighted RRF configuration recorded in the [reproduction guide](benchmarking.md).

## Index lifecycle

The BM25 store is built once and may be reused for subsequent requests. A single-query HNSW call builds an in-memory index, optionally saving it to disk. Batch runners build HNSW once, reuse it across queries, and report index build and query timings separately. Native C++ programs accept corpus and query embeddings and metadata through command-line arguments. Their batch mode processes several query IDs in one native invocation.

The optional local RAG layer loads a generation model and reuses the configured retrieval backends. It is a research demonstration and the retrieval evaluation is independent of answer generation.
