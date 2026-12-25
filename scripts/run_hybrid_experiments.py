from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.bm25_search import run_bm25_batch
from hnsw_retrieval.embedding import load_jsonl_records
from hnsw_retrieval.hnsw_search import run_hnsw_batch
from hnsw_retrieval.hybrid_search import run_hybrid_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行系统线实验：BM25、HNSW 与 Hybrid 对比。"
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=100,
        help="参与实验的 query 数量；小于等于 0 表示使用全部 query。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="每个 query 返回的最大 top-k。",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["bm25", "hnsw", "hybrid"],
        choices=["bm25", "hnsw", "hybrid"],
        help="参与实验的方法列表。",
    )
    parser.add_argument(
        "--processed-data-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval",
        help="处理后文本数据目录。",
    )
    parser.add_argument(
        "--vector-store-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store",
        help="向量库目录。",
    )
    parser.add_argument(
        "--bm25-store-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "bm25_store",
        help="BM25 倒排索引目录。",
    )
    parser.add_argument(
        "--qrels-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "qrels.jsonl",
        help="qrels 文件路径。",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments" / "hybrid_retrieval",
        help="实验输出根目录。",
    )
    parser.add_argument(
        "--bm25-k1",
        type=float,
        default=1.5,
        help="BM25 参数 k1。",
    )
    parser.add_argument(
        "--bm25-b",
        type=float,
        default=0.75,
        help="BM25 参数 b。",
    )
    parser.add_argument(
        "--hybrid-bm25-top-k",
        type=int,
        default=20,
        help="Hybrid 中 BM25 候选集大小。",
    )
    parser.add_argument(
        "--hybrid-hnsw-top-k",
        type=int,
        default=20,
        help="Hybrid 中 HNSW 候选集大小。",
    )
    parser.add_argument(
        "--hybrid-rrf-k",
        type=int,
        default=20,
        help="Hybrid 中 RRF 平滑常数。",
    )
    parser.add_argument(
        "--hybrid-bm25-weight",
        type=float,
        default=1.0,
        help="Hybrid 中 BM25 分支的加权 RRF 权重。",
    )
    parser.add_argument(
        "--hybrid-hnsw-weight",
        type=float,
        default=2.0,
        help="Hybrid 中 HNSW 分支的加权 RRF 权重。",
    )
    parser.add_argument(
        "--hybrid-hnsw-anchor-k",
        type=int,
        default=4,
        help="Hybrid 中直接保留的 HNSW 头部 doc 数量。",
    )
    parser.add_argument(
        "--M",
        type=int,
        default=16,
        help="HNSW 参数 M。",
    )
    parser.add_argument(
        "--ef-construction",
        type=int,
        default=200,
        help="HNSW 参数 efConstruction。",
    )
    parser.add_argument(
        "--ef-search",
        type=int,
        default=200,
        help="HNSW 参数 efSearch。",
    )
    parser.add_argument(
        "--space",
        choices=["cosine", "l2", "ip"],
        default="cosine",
        help="HNSW 距离空间。",
    )
    parser.add_argument(
        "--force-rebuild-bm25",
        action="store_true",
        help="强制重建 BM25 倒排索引。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qrels_map = load_qrels_map(args.qrels_path)
    query_ids = select_query_ids(qrels_map, args.query_limit)

    run_name = datetime.now().strftime("hybrid_run_%Y%m%d_%H%M%S")
    run_dir = args.output_root / run_name
    raw_dir = run_dir / "raw_results"
    raw_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "query_limit": args.query_limit,
        "actual_query_count": len(query_ids),
        "top_k": args.top_k,
        "methods": args.methods,
        "query_ids": query_ids,
        "qrels_path": str(args.qrels_path),
        "processed_data_dir": str(args.processed_data_dir),
        "vector_store_dir": str(args.vector_store_dir),
        "bm25_store_dir": str(args.bm25_store_dir),
        "bm25": {
            "k1": args.bm25_k1,
            "b": args.bm25_b,
        },
        "hnsw": {
            "M": args.M,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
            "space": args.space,
        },
        "hybrid": {
            "bm25_top_k": args.hybrid_bm25_top_k,
            "hnsw_top_k": args.hybrid_hnsw_top_k,
            "rrf_k": args.hybrid_rrf_k,
            "bm25_weight": args.hybrid_bm25_weight,
            "hnsw_weight": args.hybrid_hnsw_weight,
            "hnsw_anchor_k": args.hybrid_hnsw_anchor_k,
        },
    }
    write_json(run_dir / "config.json", config)

    batch_results: dict[str, dict[str, Any]] = {}
    for method in args.methods:
        print(f"[hybrid-exp] 开始运行 {method}")
        method_dir = raw_dir / method
        if method == "bm25":
            batch_results[method] = run_bm25_batch(
                corpus_chunks_path=args.processed_data_dir / "corpus_chunks.jsonl",
                queries_path=args.processed_data_dir / "queries.jsonl",
                bm25_store_dir=args.bm25_store_dir,
                query_ids=query_ids,
                top_k=args.top_k,
                k1=args.bm25_k1,
                b=args.bm25_b,
                output_dir=method_dir,
                force_rebuild=args.force_rebuild_bm25,
            )
        elif method == "hnsw":
            batch_results[method] = run_hnsw_batch(
                corpus_embeddings_path=args.vector_store_dir / "corpus_embeddings.npy",
                corpus_metadata_path=args.vector_store_dir / "corpus_metadata.jsonl",
                query_embeddings_path=args.vector_store_dir / "query_embeddings.npy",
                query_metadata_path=args.vector_store_dir / "query_metadata.jsonl",
                query_ids=query_ids,
                top_k=args.top_k,
                M=args.M,
                ef_construction=args.ef_construction,
                ef_search=args.ef_search,
                space=args.space,
                output_dir=method_dir,
                save_index=False,
            )
        else:
            batch_results[method] = run_hybrid_batch(
                corpus_chunks_path=args.processed_data_dir / "corpus_chunks.jsonl",
                queries_path=args.processed_data_dir / "queries.jsonl",
                bm25_store_dir=args.bm25_store_dir,
                corpus_embeddings_path=args.vector_store_dir / "corpus_embeddings.npy",
                corpus_metadata_path=args.vector_store_dir / "corpus_metadata.jsonl",
                query_embeddings_path=args.vector_store_dir / "query_embeddings.npy",
                query_metadata_path=args.vector_store_dir / "query_metadata.jsonl",
                query_ids=query_ids,
                top_k=args.top_k,
                bm25_top_k=args.hybrid_bm25_top_k,
                hnsw_top_k=args.hybrid_hnsw_top_k,
                rrf_k=args.hybrid_rrf_k,
                bm25_weight=args.hybrid_bm25_weight,
                hnsw_weight=args.hybrid_hnsw_weight,
                hnsw_anchor_k=args.hybrid_hnsw_anchor_k,
                bm25_k1=args.bm25_k1,
                bm25_b=args.bm25_b,
                hnsw_M=args.M,
                hnsw_ef_construction=args.ef_construction,
                hnsw_ef_search=args.ef_search,
                hnsw_space=args.space,
                output_dir=method_dir,
                force_rebuild_bm25=False,
            )

        write_json(run_dir / f"{method}_batch.json", batch_results[method])

    per_query_rows = build_per_query_rows(batch_results, qrels_map, args.top_k)
    summary_rows = build_summary_rows(batch_results, per_query_rows, args.top_k)

    write_csv(run_dir / "per_query_results.csv", per_query_rows)
    write_csv(run_dir / "summary.csv", summary_rows)
    write_summary_markdown(
        path=run_dir / "summary.md",
        config=config,
        summary_rows=summary_rows,
    )

    print(f"[hybrid-exp] 实验输出目录: {run_dir}")


def load_qrels_map(path: Path) -> dict[str, str]:
    qrels_map: dict[str, str] = {}
    for item in load_jsonl_records(path):
        query_id = str(item["query_id"])
        if query_id in qrels_map:
            continue
        qrels_map[query_id] = str(item["doc_id"])
    return qrels_map


def select_query_ids(qrels_map: dict[str, str], query_limit: int) -> list[str]:
    query_ids = list(qrels_map.keys())
    if query_limit <= 0:
        return query_ids
    return query_ids[:query_limit]


def build_per_query_rows(
    batch_results: dict[str, dict[str, Any]],
    qrels_map: dict[str, str],
    top_k: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, batch_payload in batch_results.items():
        for result in batch_payload["results"]:
            query_id = str(result["query_id"])
            relevant_doc_id = str(qrels_map[query_id])
            doc_ids = unique_doc_ids([str(hit["doc_id"]) for hit in result["hits"]])
            rows.append(
                {
                    "method": method,
                    "query_id": query_id,
                    "relevant_doc_id": relevant_doc_id,
                    "top1_hit": int(relevant_doc_id in doc_ids[:1]),
                    "top5_hit": int(relevant_doc_id in doc_ids[:5]),
                    "top10_hit": int(relevant_doc_id in doc_ids[:10]),
                    "mrr_at_10": round(mrr_at_k(doc_ids, relevant_doc_id, 10), 6),
                    "ndcg_at_10": round(ndcg_at_k(doc_ids, relevant_doc_id, 10), 6),
                    "build_seconds": float(result["build_seconds"]),
                    "query_seconds": float(result["query_seconds"]),
                    "hit_count": int(result["hit_count"]),
                    "top_k": top_k,
                }
            )
    return rows


def build_summary_rows(
    batch_results: dict[str, dict[str, Any]],
    per_query_rows: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for method in sorted(batch_results.keys()):
        rows = [row for row in per_query_rows if row["method"] == method]
        batch_payload = batch_results[method]
        summary_rows.append(
            {
                "method": method,
                "query_count": len(rows),
                "top_k": top_k,
                "avg_build_seconds": round(float(batch_payload["build_seconds"]), 6),
                "avg_query_seconds": round(statistics.mean(row["query_seconds"] for row in rows), 6),
                "recall_at_1": round(statistics.mean(row["top1_hit"] for row in rows), 4),
                "recall_at_5": round(statistics.mean(row["top5_hit"] for row in rows), 4),
                "recall_at_10": round(statistics.mean(row["top10_hit"] for row in rows), 4),
                "mrr_at_10": round(statistics.mean(row["mrr_at_10"] for row in rows), 4),
                "ndcg_at_10": round(statistics.mean(row["ndcg_at_10"] for row in rows), 4),
            }
        )
    return summary_rows


def find_relevant_rank(doc_ids: list[str], relevant_doc_id: str) -> int | None:
    for rank, doc_id in enumerate(doc_ids, start=1):
        if str(doc_id) == relevant_doc_id:
            return rank
    return None


def mrr_at_k(doc_ids: list[str], relevant_doc_id: str, k: int) -> float:
    rank = find_relevant_rank(doc_ids[:k], relevant_doc_id)
    if rank is None:
        return 0.0
    return 1.0 / rank


def ndcg_at_k(doc_ids: list[str], relevant_doc_id: str, k: int) -> float:
    rank = find_relevant_rank(doc_ids[:k], relevant_doc_id)
    if rank is None:
        return 0.0
    return 1.0 / math.log2(rank + 1.0)


def unique_doc_ids(doc_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        ordered.append(doc_id)
    return ordered


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(
    *,
    path: Path,
    config: dict[str, Any],
    summary_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# 系统线检索实验",
        "",
        "## 实验配置",
        "",
        f"- query 数量：`{config['actual_query_count']}`",
        f"- top-k：`{config['top_k']}`",
        f"- 方法：`{', '.join(config['methods'])}`",
        f"- BM25：`k1={config['bm25']['k1']}, b={config['bm25']['b']}`",
        f"- HNSW：`M={config['hnsw']['M']}, efConstruction={config['hnsw']['ef_construction']}, efSearch={config['hnsw']['ef_search']}`",
        f"- Hybrid：`bm25_top_k={config['hybrid']['bm25_top_k']}, hnsw_top_k={config['hybrid']['hnsw_top_k']}, "
        f"rrf_k={config['hybrid']['rrf_k']}, bm25_weight={config['hybrid']['bm25_weight']}, "
        f"hnsw_weight={config['hybrid']['hnsw_weight']}, hnsw_anchor_k={config['hybrid']['hnsw_anchor_k']}`",
        "",
        "## 汇总表",
        "",
        "| method | query_count | avg_build_seconds | avg_query_seconds | recall@1 | recall@5 | recall@10 | mrr@10 | ndcg@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['query_count']} | {row['avg_build_seconds']:.6f} | "
            f"{row['avg_query_seconds']:.6f} | {row['recall_at_1']:.4f} | {row['recall_at_5']:.4f} | "
            f"{row['recall_at_10']:.4f} | {row['mrr_at_10']:.4f} | {row['ndcg_at_10']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
