"""Try lexical, vector, and hybrid retrieval on a tiny synthetic corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hnsw_retrieval.bm25_search import run_bm25_query
from hnsw_retrieval.embedding import vectorize_dataset
from hnsw_retrieval.hnsw_search import run_hnsw_query
from hnsw_retrieval.hybrid_search import run_hybrid_query
from hnsw_retrieval.preprocess import RawDocument, build_chunks, write_jsonl


DOCUMENTS = [
    ("vector-index", "Vector indexing", "向量检索使用 HNSW 图索引，实现近似最近邻搜索，降低查询延迟。"),
    ("bm25", "Lexical retrieval", "BM25 通过倒排索引、词频和逆文档频率检索关键词。"),
    ("fusion", "Rank fusion", "RRF 融合词法检索与向量检索的排名，形成混合检索结果。"),
    ("embedding", "Text embeddings", "文本嵌入模型将文档和查询编码为稠密向量。"),
    ("cache", "Caching", "缓存保存重复查询的结果，减少服务端重复计算。"),
    ("metrics", "Evaluation", "Recall、MRR 和 nDCG 用来评估检索正确性及排序质量。"),
]
QUERY = {"query_id": "1", "text": "HNSW 向量检索和查询延迟"}


def show_result(result: dict) -> None:
    print(f"\n{result['method']} ({result['query_seconds'] * 1000:.3f} ms)")
    for hit in result["hits"]:
        print(f"  {hit['rank']}. {hit['title']} [{hit['doc_id']}]")
    if not any(hit["doc_id"] == "vector-index" for hit in result["hits"]):
        raise RuntimeError("The reference document was not retrieved by the example.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "example")
    parser.add_argument("--bm25-only", action="store_true", help="Skip the optional HNSW dependency.")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    chunks_path = output / "corpus_chunks.jsonl"
    queries_path = output / "queries.jsonl"
    bm25_store = output / "bm25_store"
    vector_store = output / "vector_store"
    runs = output / "retrieval_runs"

    docs = [
        RawDocument(doc_id=doc_id, title=title, source="synthetic", source_path="example", text=body)
        for doc_id, title, body in DOCUMENTS
    ]
    write_jsonl(chunks_path, build_chunks(docs, max_chars=220, overlap_chars=40))
    queries_path.write_text(json.dumps(QUERY, ensure_ascii=False) + "\n", encoding="utf-8")
    qrel = {"query_id": "1", "doc_id": "vector-index", "score": 1}
    (output / "qrels.jsonl").write_text(json.dumps(qrel) + "\n", encoding="utf-8")

    lexical_paths = {
        "corpus_chunks_path": chunks_path,
        "queries_path": queries_path,
        "bm25_store_dir": bm25_store,
    }
    show_result(run_bm25_query(**lexical_paths, query_id="1", top_k=3, output_dir=runs / "bm25", force_rebuild=True))

    # The deterministic hashing backend is for this offline example only.
    vectorize_dataset(
        chunks_path=chunks_path,
        queries_path=queries_path,
        output_dir=vector_store,
        backend="hashing",
        query_instruction="",
    )
    if args.bm25_only:
        return

    vector_paths = {
        "corpus_embeddings_path": vector_store / "corpus_embeddings.npy",
        "corpus_metadata_path": vector_store / "corpus_metadata.jsonl",
        "query_embeddings_path": vector_store / "query_embeddings.npy",
        "query_metadata_path": vector_store / "query_metadata.jsonl",
    }
    show_result(run_hnsw_query(**vector_paths, query_id="1", top_k=3, output_dir=runs / "hnsw"))
    show_result(run_hybrid_query(
        **lexical_paths,
        **vector_paths,
        query_id="1",
        top_k=3,
        hnsw_anchor_k=1,
        output_dir=runs / "hybrid",
    ))
    print(f"\nGenerated sample data and results in {output}")


if __name__ == "__main__":
    main()
