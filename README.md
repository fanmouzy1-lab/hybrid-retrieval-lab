# Hybrid Retrieval Lab

**A Chinese knowledge-base retrieval engine and benchmark suite built around BM25, HNSW, and reciprocal rank fusion.**

[中文说明](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Reproduce the benchmarks](docs/benchmarking.md) · [MIT License](LICENSE)

Hybrid Retrieval Lab explores the retrieval infrastructure behind retrieval-augmented generation (RAG). It places sparse search, dense vector search, graph-based approximate nearest-neighbor search (ANN), and hybrid ranking in a shared Python/C++ experiment framework. The project originated from an undergraduate thesis on hybrid retrieval for Chinese knowledge bases.

## Highlights

- **Sparse retrieval** — custom BM25 implementation with a Chinese bigram tokenizer, an inverted index, and reusable on-disk artifacts.
- **Dense retrieval** — BGE Chinese text embeddings and HNSW powered by `hnswlib`.
- **Native baselines** — C++17 implementations of exhaustive vector search and single-layer graph ANN.
- **Hybrid ranking** — document-level weighted RRF, HNSW head preservation, and retrieval provenance.
- **Evaluation** — common corpora, query sets, relevance judgments, and metrics, with parameter sweeps and a Pyserini BM25 cross-check.
- **Interactive demos** — saved-result comparison, live search, vector-algorithm comparison, and an optional local RAG interface.

## Benchmark highlights

The original thesis experiments used [MTEB MedicalRetrieval](https://huggingface.co/datasets/mteb/MedicalRetrieval), with **100,999 documents** and **114,292 chunks**. These are recorded thesis results from a local Windows machine (AMD Ryzen 7, 16 GB RAM), with BGE-small Chinese embeddings. The aggregate CSV files from the original experiment runs are included in [`benchmarks/medical_retrieval/`](benchmarks/medical_retrieval/).

![Recorded thesis benchmark results comparing vector retrieval speed and hybrid retrieval quality](docs/assets/benchmark-overview.png)

### Vector retrieval — 20 queries

| Method | Recall@10 | Mean query latency | Index build time |
|---|---:|---:|---:|
| Brute force (C++) | 75.0% | 39.225 ms | 0.000 s |
| HNSW (hnswlib) | 75.0% | 1.042 ms | 14.224 s |
| Single-layer graph ANN (C++) | 20.0% | 0.400 ms | 30.138 s |

HNSW achieved **37.6× faster mean query time** than exhaustive search at the same Recall@10 in this experiment.

### Hybrid retrieval — 100 queries

| Method | Recall@10 | MRR@10 | nDCG@10 | Mean query latency |
|---|---:|---:|---:|---:|
| BM25 | 31.0% | 0.2389 | 0.2557 | 23.210 ms |
| HNSW | 58.0% | 0.4871 | 0.5097 | 0.737 ms |
| **Hybrid** | **60.0%** | **0.4906** | **0.5170** | 23.902 ms |

Hybrid improved Recall@10 by two percentage points over HNSW, with a modest ranking-quality gain and higher query latency. The [benchmark guide](docs/benchmarking.md) records the parameters, input data revision, timing boundaries, and experiment commands. The measured times use precomputed query embeddings.

## How it works

```mermaid
flowchart TD
    A[Chinese knowledge-base documents] --> B[Clean and chunk]
    B --> C[Inverted index]
    B --> D[Text embeddings]
    D --> E[HNSW graph]
    Q[Query] --> F[BM25 candidate retrieval]
    Q --> G[Query embedding and vector retrieval]
    C --> F
    E --> G
    F --> H[Document-level weighted RRF]
    G --> H
    H --> I[Ranked results and provenance]
    I --> J[Evaluation and interactive demos]
    I --> K[Optional local LLM answer generation]
```

## Quick start

Python 3.12 was used for the thesis and the local release smoke test. Install a C++ compiler if your platform needs to build `hnswlib` from source.

From the repository root, create a virtual environment and activate it.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the vector-search extra and run the included synthetic example. It works offline after installing dependencies and uses a deterministic character-hashing embedding backend so no model or dataset downloads are needed.

```bash
python -m pip install -e '.[vector]'
python examples/quickstart.py
```

The example generates six sample documents, an inverted index, vector artifacts, and top-three search results for BM25, HNSW, and Hybrid under `data/example/`. All three methods retrieve the reference document.

For the lightweight BM25-only path, use `python -m pip install -e .` and `python examples/quickstart.py --bm25-only`.

### Run the native C++ search methods

With GCC or Clang and C++17 support installed, build both baselines.

```bash
python scripts/build_cpp.py
python scripts/run_retrieval.py --method brute_force --query-id 1 --top-k 3 --vector-store-dir data/example/vector_store --output-dir data/example/retrieval_runs
python scripts/run_retrieval.py --method single_layer_ann --query-id 1 --top-k 3 --vector-store-dir data/example/vector_store --output-dir data/example/retrieval_runs
```

The build uses the compiler configured by `CXX`, or `g++` by default. Pass `--compiler clang++` to choose Clang explicitly.

## Run the research pipeline

Install the dataset and model dependencies, preprocess the pinned dataset revision, and generate BGE embeddings.

```bash
python -m pip install -e '.[benchmark]'
python scripts/run_preprocess.py
python scripts/run_vectorize.py --device cpu
```

The first run downloads the benchmark data and the embedding model, then writes generated data under `data/`. For cached data, use `--skip-download` on the preprocessing script and `--local-files-only` on the vectorization script as appropriate.

All five query modes use one CLI. The following command applies the thesis hybrid configuration.

```bash
python scripts/run_retrieval.py --method hybrid --query-id 1 --top-k 10 --hybrid-bm25-top-k 20 --hybrid-hnsw-top-k 100 --hybrid-rrf-k 40
```

Repeat the formal system-level benchmark and, after building the C++ binaries, the vector-retrieval benchmark.

```bash
python scripts/run_hybrid_experiments.py --query-limit 100 --top-k 10 --hybrid-bm25-top-k 20 --hybrid-hnsw-top-k 100 --hybrid-rrf-k 40
python scripts/build_cpp.py
python scripts/run_formal_algorithm_experiments.py --query-limit 20 --top-k 10
```

See [the benchmark guide](docs/benchmarking.md) for BM25 validation, parameter sweeps, and output formats. Formal runs may take substantial time and memory, especially the C++ graph baseline and corpus-size sweeps.

### Interactive demos

After the formal runs generate their results, start one of the original local web interfaces.

| Entry point | Local URL | Purpose |
|---|---|---|
| `python scripts/run_step14_demo.py` | [localhost:8765](http://127.0.0.1:8765) | Saved research results and algorithm summaries |
| `python scripts/run_step14_demo_live.py` | [localhost:8775](http://127.0.0.1:8775) | Live BM25, HNSW, and Hybrid retrieval |
| `python scripts/run_step14_algorithm_demo_live.py` | [localhost:8785](http://127.0.0.1:8785) | Live vector algorithm comparison |
| `python scripts/run_local_rag_web.py` | [localhost:8788](http://127.0.0.1:8788) | Optional retrieval-augmented answer generation |

The RAG interface also requires `python -m pip install -e '.[rag]'` and a local generation model (default `Qwen/Qwen2.5-0.5B-Instruct`). The `--allow-remote-files` option enables model download. These are development demos with Chinese-language UI labels.

## Repository layout

```text
hybrid-retrieval-lab/
├── src/hnsw_retrieval/      # Python retrieval, preprocessing, and embeddings
├── cpp/                    # C++17 exhaustive and graph ANN baselines
├── scripts/                # Build, query, benchmark, and demo entry points
├── examples/               # Offline synthetic example
├── benchmarks/             # Original aggregate thesis results
├── docs/                   # Architecture and benchmark reproduction
├── pyproject.toml          # Python packaging and optional dependencies
└── LICENSE                 # MIT
```

The local `data/`, `experiments/`, and `bin/` directories are generated by these commands. The repository carries the research code and aggregate benchmark results and downloads external datasets and models from their upstream sources.

## Academic context

This project accompanies the undergraduate thesis *Research on Hybrid Retrieval Algorithms for Chinese Knowledge Bases Based on Hierarchical Navigable Small World Graphs*. It focuses on the engineering implementation and evaluation of existing retrieval techniques.

The algorithms are research prototypes. Results depend on the hardware, query set, dataset revision, model, and parameter choices. The medical dataset is used as an information-retrieval evaluation task.

## License

Project source code and repository documentation are licensed under the [MIT License](LICENSE). Dataset, model, and third-party dependency licenses apply to their respective materials. The project uses [hnswlib](https://github.com/nmslib/hnswlib), [Pyserini](https://github.com/castorini/pyserini), and [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5).
