from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.bm25_search import BM25Retriever, TOKENIZER_NAME, tokenize_text
from hnsw_retrieval.embedding import load_jsonl_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行自实现 BM25 与 Pyserini BM25 的对照校验实验。"
    )
    parser.add_argument(
        "--corpus-chunks-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "corpus_chunks.jsonl",
        help="语料 chunk 文件路径。",
    )
    parser.add_argument(
        "--queries-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "queries.jsonl",
        help="query 文件路径。",
    )
    parser.add_argument(
        "--qrels-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "qrels.jsonl",
        help="qrels 文件路径。",
    )
    parser.add_argument(
        "--bm25-store-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "bm25_store",
        help="自实现 BM25 倒排索引目录。",
    )
    parser.add_argument(
        "--pyserini-work-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "pyserini_bm25_validation",
        help="Pyserini 对照实验工作目录。",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments" / "bm25_validation",
        help="实验输出根目录。",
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
        "--k1",
        type=float,
        default=1.5,
        help="BM25 参数 k1。",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=0.75,
        help="BM25 参数 b。",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Pyserini 建索引线程数。",
    )
    parser.add_argument(
        "--force-rebuild-bm25",
        action="store_true",
        help="强制重建自实现 BM25 倒排索引。",
    )
    parser.add_argument(
        "--force-rebuild-pyserini",
        action="store_true",
        help="强制重建 Pyserini 预切词语料与 Lucene 索引。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query_lookup = build_query_lookup(load_jsonl_records(args.queries_path))
    qrels_map = load_qrels_map(args.qrels_path)
    query_ids = select_query_ids(qrels_map, args.query_limit)

    run_name = datetime.now().strftime("bm25_validation_%Y%m%d_%H%M%S")
    run_dir = args.output_root / run_name
    raw_dir = run_dir / "raw_results"
    ours_dir = raw_dir / "ours"
    pyserini_dir = raw_dir / "pyserini"
    ours_dir.mkdir(parents=True, exist_ok=True)
    pyserini_dir.mkdir(parents=True, exist_ok=True)

    retriever = BM25Retriever.load_or_build(
        corpus_chunks_path=args.corpus_chunks_path,
        queries_path=args.queries_path,
        bm25_store_dir=args.bm25_store_dir,
        k1=args.k1,
        b=args.b,
        force_rebuild=args.force_rebuild_bm25,
    )
    chunk_lookup = {
        str(record["chunk_id"]): record
        for record in retriever.doc_store
    }

    pyserini_manifest = ensure_pyserini_index(
        doc_store=retriever.doc_store,
        pyserini_work_dir=args.pyserini_work_dir,
        threads=args.threads,
        force_rebuild=args.force_rebuild_pyserini,
    )

    pyserini_results, pyserini_summary = run_pyserini_queries(
        index_dir=Path(pyserini_manifest["index_dir"]),
        query_ids=query_ids,
        query_lookup=query_lookup,
        chunk_lookup=chunk_lookup,
        top_k=args.top_k,
        k1=args.k1,
        b=args.b,
        build_seconds=float(pyserini_manifest["build_seconds"]),
    )

    ours_results = run_ours_queries(
        retriever=retriever,
        query_ids=query_ids,
        top_k=args.top_k,
    )

    write_raw_results(ours_dir, ours_results)
    write_raw_results(pyserini_dir, pyserini_results)

    per_query_rows = build_per_query_rows(
        query_ids=query_ids,
        qrels_map=qrels_map,
        ours_results=ours_results,
        pyserini_results=pyserini_results,
    )
    summary_rows = build_summary_rows(
        ours_results=ours_results,
        pyserini_results=pyserini_results,
        per_query_rows=per_query_rows,
    )
    consistency_rows = build_consistency_rows(per_query_rows)
    mismatch_examples = build_mismatch_examples(
        per_query_rows=per_query_rows,
        ours_results=ours_results,
        pyserini_results=pyserini_results,
    )

    config = {
        "corpus_chunks_path": str(args.corpus_chunks_path),
        "queries_path": str(args.queries_path),
        "qrels_path": str(args.qrels_path),
        "bm25_store_dir": str(args.bm25_store_dir),
        "pyserini_work_dir": str(args.pyserini_work_dir),
        "pyserini_index_dir": pyserini_manifest["index_dir"],
        "query_count": len(query_ids),
        "query_ids": query_ids,
        "top_k": args.top_k,
        "k1": args.k1,
        "b": args.b,
        "tokenizer": TOKENIZER_NAME,
        "pyserini_build_seconds": pyserini_manifest["build_seconds"],
        "ours_build_seconds": retriever.build_seconds,
        "pyserini_summary": pyserini_summary,
    }

    write_json(run_dir / "config.json", config)
    write_jsonl(run_dir / "ours_results.jsonl", ours_results.values())
    write_jsonl(run_dir / "pyserini_results.jsonl", pyserini_results.values())
    write_csv(run_dir / "per_query_comparison.csv", per_query_rows)
    write_csv(run_dir / "summary.csv", summary_rows)
    write_csv(run_dir / "consistency.csv", consistency_rows)
    write_json(run_dir / "mismatch_examples.json", {"examples": mismatch_examples})
    write_summary_markdown(
        path=run_dir / "summary.md",
        config=config,
        summary_rows=summary_rows,
        consistency_rows=consistency_rows,
        mismatch_examples=mismatch_examples,
    )

    print(f"[bm25-validation] 实验输出目录: {run_dir}")


def build_query_lookup(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(record["query_id"]): record
        for record in records
    }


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


def ensure_pyserini_index(
    *,
    doc_store: list[dict[str, Any]],
    pyserini_work_dir: Path,
    threads: int,
    force_rebuild: bool,
) -> dict[str, Any]:
    pyserini_work_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = pyserini_work_dir / "jsonl_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = corpus_dir / "corpus.jsonl"
    index_dir = pyserini_work_dir / "index"
    manifest_path = pyserini_work_dir / "manifest.json"

    manifest_matches = False
    if not force_rebuild and manifest_path.exists() and index_dir.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_matches = (
            manifest.get("tokenizer") == TOKENIZER_NAME
            and int(manifest.get("doc_count", -1)) == len(doc_store)
            and Path(manifest.get("corpus_file", "")) == corpus_file
            and Path(manifest.get("index_dir", "")) == index_dir
        )
        if manifest_matches:
            return manifest

    with corpus_file.open("w", encoding="utf-8") as file:
        for record in doc_store:
            payload = {
                "id": str(record["chunk_id"]),
                "contents": " ".join(tokenize_text(str(record["text"]))),
                "doc_id": str(record["doc_id"]),
                "title": str(record["title"]),
                "source": str(record["source"]),
                "source_path": str(record["source_path"]),
                "paragraph_id": int(record["paragraph_id"]),
                "chunk_index": int(record["chunk_index"]),
                "char_count": int(record["char_count"]),
                "doc_len": int(record["doc_len"]),
                "text": str(record["text"]),
            }
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    if index_dir.exists():
        shutil.rmtree(index_dir)

    command = [
        sys.executable,
        "-m",
        "pyserini.index.lucene",
        "-collection",
        "JsonCollection",
        "-generator",
        "DefaultLuceneDocumentGenerator",
        "-threads",
        str(threads),
        "-input",
        str(corpus_dir),
        "-index",
        str(index_dir),
        "-storeRaw",
        "-storeContents",
        "-pretokenized",
    ]

    start = perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Pyserini 建索引失败。\n"
            f"command: {' '.join(command)}\n"
            f"stdout:\n{exc.stdout}\n"
            f"stderr:\n{exc.stderr}"
        ) from exc
    build_seconds = round(perf_counter() - start, 6)

    manifest = {
        "tokenizer": TOKENIZER_NAME,
        "doc_count": len(doc_store),
        "corpus_file": str(corpus_file),
        "index_dir": str(index_dir),
        "build_seconds": build_seconds,
        "index_stdout_tail": completed.stdout[-4000:],
    }
    write_json(manifest_path, manifest)
    return manifest


def run_pyserini_queries(
    *,
    index_dir: Path,
    query_ids: list[str],
    query_lookup: dict[str, dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]],
    top_k: int,
    k1: float,
    b: float,
    build_seconds: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    from pyserini.analysis import JWhiteSpaceAnalyzer
    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher(str(index_dir))
    searcher.set_analyzer(JWhiteSpaceAnalyzer())
    searcher.set_bm25(k1=k1, b=b)

    results: dict[str, dict[str, Any]] = {}
    query_seconds_list: list[float] = []
    for query_id in query_ids:
        query_record = query_lookup[str(query_id)]
        query_text = str(query_record["text"])
        tokenized_query = " ".join(tokenize_text(query_text))

        start = perf_counter()
        hits = searcher.search(tokenized_query, k=top_k) if tokenized_query else []
        query_seconds = round(perf_counter() - start, 6)
        query_seconds_list.append(query_seconds)

        payload_hits: list[dict[str, Any]] = []
        for rank, hit in enumerate(hits, start=1):
            chunk_id = str(hit.docid)
            record = chunk_lookup[chunk_id]
            payload_hits.append(
                {
                    "rank": rank,
                    "score": round(float(hit.score), 6),
                    "chunk_id": chunk_id,
                    "doc_id": str(record["doc_id"]),
                    "title": str(record["title"]),
                    "source": str(record["source"]),
                    "source_path": str(record["source_path"]),
                    "paragraph_id": int(record["paragraph_id"]),
                    "chunk_index": int(record["chunk_index"]),
                    "text": str(record["text"]),
                }
            )

        results[str(query_id)] = {
            "method": "pyserini_bm25",
            "query_id": str(query_id),
            "query_text": query_text,
            "top_k": top_k,
            "space": "lexical",
            "method_params": {
                "k1": k1,
                "b": b,
                "tokenizer": TOKENIZER_NAME,
                "backend": "pyserini",
                "analyzer": "whitespace",
            },
            "build_seconds": build_seconds,
            "query_seconds": query_seconds,
            "hit_count": len(payload_hits),
            "hits": payload_hits,
        }

    summary = {
        "query_count": len(query_ids),
        "avg_query_seconds": round(statistics.mean(query_seconds_list), 6) if query_seconds_list else 0.0,
    }
    return results, summary


def run_ours_queries(
    *,
    retriever: BM25Retriever,
    query_ids: list[str],
    top_k: int,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for query_id in query_ids:
        result = retriever.search_by_query_id(query_id=str(query_id), top_k=top_k)
        results[str(query_id)] = {
            "method": result.method,
            "query_id": result.query_id,
            "query_text": result.query_text,
            "top_k": result.top_k,
            "space": result.space,
            "method_params": result.method_params,
            "build_seconds": result.build_seconds,
            "query_seconds": result.query_seconds,
            "hit_count": result.hit_count,
            "hits": [
                {
                    "rank": hit.rank,
                    "score": hit.score,
                    "chunk_id": hit.chunk_id,
                    "doc_id": hit.doc_id,
                    "title": hit.title,
                    "source": hit.source,
                    "source_path": hit.source_path,
                    "paragraph_id": hit.paragraph_id,
                    "chunk_index": hit.chunk_index,
                    "text": hit.text,
                }
                for hit in result.hits
            ],
        }
    return results


def write_raw_results(output_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for query_id, payload in results.items():
        write_json(output_dir / f"query_{query_id}_top{payload['top_k']}.json", payload)


def build_per_query_rows(
    *,
    query_ids: list[str],
    qrels_map: dict[str, str],
    ours_results: dict[str, dict[str, Any]],
    pyserini_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query_id in query_ids:
        relevant_doc_id = str(qrels_map[str(query_id)])
        ours_doc_ids = unique_doc_ids([str(hit["doc_id"]) for hit in ours_results[str(query_id)]["hits"]])
        pyserini_doc_ids = unique_doc_ids([str(hit["doc_id"]) for hit in pyserini_results[str(query_id)]["hits"]])

        ours_rank = find_relevant_rank(ours_doc_ids, relevant_doc_id)
        pyserini_rank = find_relevant_rank(pyserini_doc_ids, relevant_doc_id)
        top10_overlap = len(set(ours_doc_ids[:10]) & set(pyserini_doc_ids[:10]))

        rows.append(
            {
                "query_id": str(query_id),
                "relevant_doc_id": relevant_doc_id,
                "ours_top1_hit": int(relevant_doc_id in ours_doc_ids[:1]),
                "ours_top5_hit": int(relevant_doc_id in ours_doc_ids[:5]),
                "ours_top10_hit": int(relevant_doc_id in ours_doc_ids[:10]),
                "pyserini_top1_hit": int(relevant_doc_id in pyserini_doc_ids[:1]),
                "pyserini_top5_hit": int(relevant_doc_id in pyserini_doc_ids[:5]),
                "pyserini_top10_hit": int(relevant_doc_id in pyserini_doc_ids[:10]),
                "ours_mrr_at_10": round(mrr_at_k(ours_doc_ids, relevant_doc_id, 10), 6),
                "pyserini_mrr_at_10": round(mrr_at_k(pyserini_doc_ids, relevant_doc_id, 10), 6),
                "ours_ndcg_at_10": round(ndcg_at_k(ours_doc_ids, relevant_doc_id, 10), 6),
                "pyserini_ndcg_at_10": round(ndcg_at_k(pyserini_doc_ids, relevant_doc_id, 10), 6),
                "ours_relevant_rank": ours_rank if ours_rank is not None else "",
                "pyserini_relevant_rank": pyserini_rank if pyserini_rank is not None else "",
                "ours_query_seconds": float(ours_results[str(query_id)]["query_seconds"]),
                "pyserini_query_seconds": float(pyserini_results[str(query_id)]["query_seconds"]),
                "top1_doc_exact_match": int(ours_doc_ids[:1] == pyserini_doc_ids[:1]),
                "top5_doc_exact_match": int(ours_doc_ids[:5] == pyserini_doc_ids[:5]),
                "top10_doc_exact_match": int(ours_doc_ids[:10] == pyserini_doc_ids[:10]),
                "top10_doc_overlap": top10_overlap,
            }
        )
    return rows


def build_summary_rows(
    *,
    ours_results: dict[str, dict[str, Any]],
    pyserini_results: dict[str, dict[str, Any]],
    per_query_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_method = {
        "ours_bm25": {
            "results": list(ours_results.values()),
            "top1_key": "ours_top1_hit",
            "top5_key": "ours_top5_hit",
            "top10_key": "ours_top10_hit",
            "mrr_key": "ours_mrr_at_10",
            "ndcg_key": "ours_ndcg_at_10",
            "query_seconds_key": "ours_query_seconds",
        },
        "pyserini_bm25": {
            "results": list(pyserini_results.values()),
            "top1_key": "pyserini_top1_hit",
            "top5_key": "pyserini_top5_hit",
            "top10_key": "pyserini_top10_hit",
            "mrr_key": "pyserini_mrr_at_10",
            "ndcg_key": "pyserini_ndcg_at_10",
            "query_seconds_key": "pyserini_query_seconds",
        },
    }

    summary_rows: list[dict[str, Any]] = []
    for method, config in rows_by_method.items():
        results = config["results"]
        summary_rows.append(
            {
                "method": method,
                "query_count": len(results),
                "avg_build_seconds": round(statistics.mean(float(item["build_seconds"]) for item in results), 6),
                "avg_query_seconds": round(statistics.mean(float(row[config["query_seconds_key"]]) for row in per_query_rows), 6),
                "recall_at_1": round(statistics.mean(float(row[config["top1_key"]]) for row in per_query_rows), 4),
                "recall_at_5": round(statistics.mean(float(row[config["top5_key"]]) for row in per_query_rows), 4),
                "recall_at_10": round(statistics.mean(float(row[config["top10_key"]]) for row in per_query_rows), 4),
                "mrr_at_10": round(statistics.mean(float(row[config["mrr_key"]]) for row in per_query_rows), 4),
                "ndcg_at_10": round(statistics.mean(float(row[config["ndcg_key"]]) for row in per_query_rows), 4),
            }
        )
    return summary_rows


def build_consistency_rows(per_query_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "metric": "top1_doc_exact_match_rate",
            "value": round(statistics.mean(float(row["top1_doc_exact_match"]) for row in per_query_rows), 4),
        },
        {
            "metric": "top5_doc_exact_match_rate",
            "value": round(statistics.mean(float(row["top5_doc_exact_match"]) for row in per_query_rows), 4),
        },
        {
            "metric": "top10_doc_exact_match_rate",
            "value": round(statistics.mean(float(row["top10_doc_exact_match"]) for row in per_query_rows), 4),
        },
        {
            "metric": "avg_top10_doc_overlap",
            "value": round(statistics.mean(float(row["top10_doc_overlap"]) for row in per_query_rows), 4),
        },
        {
            "metric": "same_relevant_rank_rate",
            "value": round(
                statistics.mean(
                    int(str(row["ours_relevant_rank"]) == str(row["pyserini_relevant_rank"]))
                    for row in per_query_rows
                ),
                4,
            ),
        },
    ]


def build_mismatch_examples(
    *,
    per_query_rows: list[dict[str, Any]],
    ours_results: dict[str, dict[str, Any]],
    pyserini_results: dict[str, dict[str, Any]],
    limit: int = 20,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in per_query_rows:
        if (
            int(row["top10_doc_exact_match"]) == 1
            and str(row["ours_relevant_rank"]) == str(row["pyserini_relevant_rank"])
        ):
            continue
        query_id = str(row["query_id"])
        examples.append(
            {
                "query_id": query_id,
                "relevant_doc_id": str(row["relevant_doc_id"]),
                "ours_relevant_rank": row["ours_relevant_rank"],
                "pyserini_relevant_rank": row["pyserini_relevant_rank"],
                "ours_top10_doc_ids": unique_doc_ids([str(hit["doc_id"]) for hit in ours_results[query_id]["hits"]])[:10],
                "pyserini_top10_doc_ids": unique_doc_ids([str(hit["doc_id"]) for hit in pyserini_results[query_id]["hits"]])[:10],
            }
        )
        if len(examples) >= limit:
            break
    return examples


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


def write_jsonl(path: Path, items: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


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
    consistency_rows: list[dict[str, Any]],
    mismatch_examples: list[dict[str, Any]],
) -> None:
    lines = [
        "# BM25 实现校验实验",
        "",
        "## 实验配置",
        "",
        f"- query 数量：`{config['query_count']}`",
        f"- top-k：`{config['top_k']}`",
        f"- BM25 参数：`k1={config['k1']}, b={config['b']}`",
        f"- tokenizer：`{config['tokenizer']}`",
        f"- Pyserini 索引目录：`{config['pyserini_index_dir']}`",
        "",
        "## 指标对比",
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

    lines.extend(
        [
            "",
            "## 排序一致性",
            "",
            "| metric | value |",
            "| --- | ---: |",
        ]
    )
    for row in consistency_rows:
        lines.append(f"| {row['metric']} | {float(row['value']):.4f} |")

    lines.extend(
        [
            "",
            "## 失配示例",
            "",
        ]
    )
    if not mismatch_examples:
        lines.append("- top-k 排序在当前样本上完全一致。")
    else:
        for example in mismatch_examples[:10]:
            lines.append(
                f"- query `{example['query_id']}`：relevant=`{example['relevant_doc_id']}`，"
                f"ours rank=`{example['ours_relevant_rank']}`，"
                f"pyserini rank=`{example['pyserini_relevant_rank']}`"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
