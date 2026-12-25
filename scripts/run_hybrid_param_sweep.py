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

from hnsw_retrieval.embedding import load_jsonl_records
from hnsw_retrieval.hybrid_search import run_hybrid_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="轻量扫描 Hybrid 默认参数，用于固定系统线正式实验口径。"
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=30,
        help="轻量参数扫描使用的 query 数量；小于等于 0 表示使用全部 query。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="评测 top-k。",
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
        default=ROOT / "experiments" / "hybrid_param_sweep",
        help="参数扫描输出根目录。",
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
        help="Hybrid 默认使用的 HNSW efSearch。",
    )
    parser.add_argument(
        "--hybrid-bm25-top-k",
        type=int,
        default=20,
        help="Hybrid 默认 BM25 候选集大小。",
    )
    parser.add_argument(
        "--hybrid-hnsw-top-k",
        type=int,
        default=20,
        help="Hybrid 默认 HNSW 候选集大小。",
    )
    parser.add_argument(
        "--hybrid-rrf-k",
        type=int,
        default=20,
        help="Hybrid 默认 RRF 平滑常数。",
    )
    parser.add_argument(
        "--hybrid-bm25-weight",
        type=float,
        default=1.0,
        help="Hybrid 默认 BM25 分支加权 RRF 权重。",
    )
    parser.add_argument(
        "--hybrid-hnsw-weight",
        type=float,
        default=2.0,
        help="Hybrid 默认 HNSW 分支加权 RRF 权重。",
    )
    parser.add_argument(
        "--hybrid-hnsw-anchor-k",
        type=int,
        default=4,
        help="Hybrid 默认直接保留的 HNSW 头部 doc 数量。",
    )
    parser.add_argument(
        "--space",
        choices=["cosine", "l2", "ip"],
        default="cosine",
        help="HNSW 距离空间。",
    )
    parser.add_argument(
        "--rrf-k-values",
        nargs="+",
        type=int,
        default=[20, 40, 60, 80, 100],
        help="RRF 平滑常数候选列表。",
    )
    parser.add_argument(
        "--bm25-topk-values",
        nargs="+",
        type=int,
        default=[20, 50, 100],
        help="Hybrid 中 BM25 候选集大小候选列表。",
    )
    parser.add_argument(
        "--hnsw-topk-values",
        nargs="+",
        type=int,
        default=[20, 50, 100],
        help="Hybrid 中 HNSW 候选集大小候选列表。",
    )
    parser.add_argument(
        "--ef-search-values",
        nargs="+",
        type=int,
        default=[20, 50, 100, 200],
        help="Hybrid 中 HNSW efSearch 候选列表。",
    )
    parser.add_argument(
        "--skip-rrf-k",
        action="store_true",
        help="跳过 rrf_k 扫描。",
    )
    parser.add_argument(
        "--skip-bm25-topk",
        action="store_true",
        help="跳过 hybrid_bm25_top_k 扫描。",
    )
    parser.add_argument(
        "--skip-hnsw-topk",
        action="store_true",
        help="跳过 hybrid_hnsw_top_k 扫描。",
    )
    parser.add_argument(
        "--skip-ef-search",
        action="store_true",
        help="跳过 efSearch 扫描。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qrels_map = load_qrels_map(args.qrels_path)
    query_ids = select_query_ids(qrels_map, args.query_limit)

    run_name = datetime.now().strftime("hybrid_param_sweep_%Y%m%d_%H%M%S")
    run_dir = args.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "query_limit": args.query_limit,
        "actual_query_count": len(query_ids),
        "top_k": args.top_k,
        "query_ids": query_ids,
        "processed_data_dir": str(args.processed_data_dir),
        "vector_store_dir": str(args.vector_store_dir),
        "bm25_store_dir": str(args.bm25_store_dir),
        "qrels_path": str(args.qrels_path),
        "defaults": {
            "bm25_k1": args.bm25_k1,
            "bm25_b": args.bm25_b,
            "M": args.M,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
            "hybrid_bm25_top_k": args.hybrid_bm25_top_k,
            "hybrid_hnsw_top_k": args.hybrid_hnsw_top_k,
            "hybrid_rrf_k": args.hybrid_rrf_k,
            "hybrid_bm25_weight": args.hybrid_bm25_weight,
            "hybrid_hnsw_weight": args.hybrid_hnsw_weight,
            "hybrid_hnsw_anchor_k": args.hybrid_hnsw_anchor_k,
            "space": args.space,
        },
    }
    write_json(run_dir / "config.json", config)

    sweep_jobs: list[tuple[str, list[int], dict[str, Any]]] = []
    if not args.skip_rrf_k:
        sweep_jobs.append(("rrf_k", args.rrf_k_values, {"rrf_k": args.hybrid_rrf_k}))
    if not args.skip_bm25_topk:
        sweep_jobs.append(("bm25_top_k", args.bm25_topk_values, {"bm25_top_k": args.hybrid_bm25_top_k}))
    if not args.skip_hnsw_topk:
        sweep_jobs.append(("hnsw_top_k", args.hnsw_topk_values, {"hnsw_top_k": args.hybrid_hnsw_top_k}))
    if not args.skip_ef_search:
        sweep_jobs.append(("ef_search", args.ef_search_values, {"ef_search": args.ef_search}))

    for sweep_name, values, _ in sweep_jobs:
        print(f"[hybrid-sweep] 开始扫描 {sweep_name}")
        sweep_dir = run_dir / sweep_name
        raw_dir = sweep_dir / "raw_results"
        raw_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, Any]] = []
        for value in values:
            batch_payload = run_hybrid_batch(
                corpus_chunks_path=args.processed_data_dir / "corpus_chunks.jsonl",
                queries_path=args.processed_data_dir / "queries.jsonl",
                bm25_store_dir=args.bm25_store_dir,
                corpus_embeddings_path=args.vector_store_dir / "corpus_embeddings.npy",
                corpus_metadata_path=args.vector_store_dir / "corpus_metadata.jsonl",
                query_embeddings_path=args.vector_store_dir / "query_embeddings.npy",
                query_metadata_path=args.vector_store_dir / "query_metadata.jsonl",
                query_ids=query_ids,
                top_k=args.top_k,
                bm25_top_k=value if sweep_name == "bm25_top_k" else args.hybrid_bm25_top_k,
                hnsw_top_k=value if sweep_name == "hnsw_top_k" else args.hybrid_hnsw_top_k,
                rrf_k=value if sweep_name == "rrf_k" else args.hybrid_rrf_k,
                bm25_weight=args.hybrid_bm25_weight,
                hnsw_weight=args.hybrid_hnsw_weight,
                hnsw_anchor_k=args.hybrid_hnsw_anchor_k,
                bm25_k1=args.bm25_k1,
                bm25_b=args.bm25_b,
                hnsw_M=args.M,
                hnsw_ef_construction=args.ef_construction,
                hnsw_ef_search=value if sweep_name == "ef_search" else args.ef_search,
                hnsw_space=args.space,
                output_dir=raw_dir / f"{sweep_name}_{value}",
                force_rebuild_bm25=False,
            )
            write_json(sweep_dir / f"{sweep_name}_{value}_batch.json", batch_payload)
            rows.append(
                summarize_batch_payload(
                    parameter_name=sweep_name,
                    parameter_value=value,
                    batch_payload=batch_payload,
                    qrels_map=qrels_map,
                )
            )

        recommended_row = pick_recommended_row(rows)
        write_csv(sweep_dir / "summary.csv", rows)
        write_json(sweep_dir / "recommended_setting.json", recommended_row)
        write_summary_markdown(
            path=sweep_dir / "summary.md",
            sweep_name=sweep_name,
            rows=rows,
            recommended_row=recommended_row,
        )

    print(f"[hybrid-sweep] 输出目录: {run_dir}")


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


def summarize_batch_payload(
    *,
    parameter_name: str,
    parameter_value: int,
    batch_payload: dict[str, Any],
    qrels_map: dict[str, str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for result in batch_payload["results"]:
        query_id = str(result["query_id"])
        relevant_doc_id = str(qrels_map[query_id])
        doc_ids = unique_doc_ids([str(hit["doc_id"]) for hit in result["hits"]])
        rows.append(
            {
                "query_id": query_id,
                "top1_hit": int(relevant_doc_id in doc_ids[:1]),
                "top5_hit": int(relevant_doc_id in doc_ids[:5]),
                "top10_hit": int(relevant_doc_id in doc_ids[:10]),
                "mrr_at_10": mrr_at_k(doc_ids, relevant_doc_id, 10),
                "ndcg_at_10": ndcg_at_k(doc_ids, relevant_doc_id, 10),
                "query_seconds": float(result["query_seconds"]),
            }
        )

    return {
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "query_count": len(rows),
        "avg_build_seconds": round(float(batch_payload["build_seconds"]), 6),
        "avg_query_seconds": round(statistics.mean(row["query_seconds"] for row in rows), 6),
        "recall_at_1": round(statistics.mean(row["top1_hit"] for row in rows), 4),
        "recall_at_5": round(statistics.mean(row["top5_hit"] for row in rows), 4),
        "recall_at_10": round(statistics.mean(row["top10_hit"] for row in rows), 4),
        "mrr_at_10": round(statistics.mean(row["mrr_at_10"] for row in rows), 4),
        "ndcg_at_10": round(statistics.mean(row["ndcg_at_10"] for row in rows), 4),
    }


def pick_recommended_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        rows,
        key=lambda row: (
            float(row["recall_at_10"]),
            float(row["mrr_at_10"]),
            float(row["ndcg_at_10"]),
            -float(row["avg_query_seconds"]),
        ),
    )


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
    sweep_name: str,
    rows: list[dict[str, Any]],
    recommended_row: dict[str, Any],
) -> None:
    lines = [
        f"# Hybrid 参数扫描：{sweep_name}",
        "",
        "## 推荐默认值",
        "",
        f"- 建议 `{sweep_name} = {recommended_row['parameter_value']}`",
        f"- 选择依据：优先 `Recall@10`，再看 `MRR@10`、`nDCG@10`，最后看平均查询耗时。",
        "",
        "## 汇总表",
        "",
        "| value | avg_build_seconds | avg_query_seconds | recall@1 | recall@5 | recall@10 | mrr@10 | ndcg@10 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['parameter_value']} | {row['avg_build_seconds']:.6f} | {row['avg_query_seconds']:.6f} | "
            f"{row['recall_at_1']:.4f} | {row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} | "
            f"{row['mrr_at_10']:.4f} | {row['ndcg_at_10']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
