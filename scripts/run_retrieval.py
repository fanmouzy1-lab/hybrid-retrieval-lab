from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.bm25_search import run_bm25_query
from hnsw_retrieval.hnsw_search import run_hnsw_query
from hnsw_retrieval.hybrid_search import run_hybrid_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="统一运行 BM25、HNSW、Hybrid、brute-force 或单层图 ANN 检索。"
    )
    parser.add_argument(
        "--method",
        choices=["bm25", "hnsw", "hybrid", "brute_force", "single_layer_ann"],
        required=True,
        help="检索方法。",
    )
    parser.add_argument(
        "--query-id",
        required=True,
        help="要检索的 query_id。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="返回前 k 个结果。",
    )
    parser.add_argument(
        "--vector-store-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store",
        help="向量库目录。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "retrieval_runs",
        help="统一输出目录。",
    )
    parser.add_argument(
        "--processed-data-dir",
        type=Path,
        default=None,
        help="文本数据目录；默认取 vector_store 的上一级目录。",
    )
    parser.add_argument(
        "--bm25-store-dir",
        type=Path,
        default=None,
        help="BM25 倒排索引目录；默认取 processed_data_dir/bm25_store。",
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
        "--rebuild-bm25-index",
        action="store_true",
        help="强制重建 BM25 倒排索引。",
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
        help="Hybrid 中 RRF 的平滑常数 k。",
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
        help="向量距离空间。",
    )
    parser.add_argument(
        "--save-index",
        action="store_true",
        help="仅对 HNSW 生效，保存索引文件。",
    )
    parser.add_argument(
        "--bruteforce-exe",
        type=Path,
        default=ROOT / "bin" / f"bruteforce_search{EXE_SUFFIX}",
        help="C++ brute-force 可执行文件路径。",
    )
    parser.add_argument(
        "--single-ann-exe",
        type=Path,
        default=ROOT / "bin" / f"single_layer_ann{EXE_SUFFIX}",
        help="C++ 单层图 ANN 可执行文件路径。",
    )
    parser.add_argument(
        "--max-degree",
        type=int,
        default=8,
        help="单层图 ANN 的最大邻接度。",
    )
    parser.add_argument(
        "--build-ef",
        type=int,
        default=32,
        help="单层图 ANN 建图时的候选扩展宽度。",
    )
    parser.add_argument(
        "--search-ef",
        type=int,
        default=32,
        help="单层图 ANN 查询时的候选扩展宽度。",
    )
    parser.add_argument(
        "--warmup-bruteforce",
        type=int,
        default=128,
        help="单层图 ANN 建图初期使用暴力邻居搜索的节点数。",
    )
    parser.add_argument(
        "--build-progress-interval",
        type=int,
        default=10000,
        help="单层图 ANN 建图进度打印间隔。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vector_store = args.vector_store_dir
    method_output_dir = args.output_dir / args.method
    method_output_dir.mkdir(parents=True, exist_ok=True)

    if args.method == "bm25":
        processed_data_dir = args.processed_data_dir or vector_store.parent
        bm25_store_dir = args.bm25_store_dir or processed_data_dir / "bm25_store"
        result = run_bm25_query(
            corpus_chunks_path=processed_data_dir / "corpus_chunks.jsonl",
            queries_path=processed_data_dir / "queries.jsonl",
            bm25_store_dir=bm25_store_dir,
            query_id=args.query_id,
            top_k=args.top_k,
            k1=args.bm25_k1,
            b=args.bm25_b,
            output_dir=method_output_dir,
            force_rebuild=args.rebuild_bm25_index,
        )
        result.pop("result_file", None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.method == "hnsw":
        result = run_hnsw_query(
            corpus_embeddings_path=vector_store / "corpus_embeddings.npy",
            corpus_metadata_path=vector_store / "corpus_metadata.jsonl",
            query_embeddings_path=vector_store / "query_embeddings.npy",
            query_metadata_path=vector_store / "query_metadata.jsonl",
            query_id=args.query_id,
            top_k=args.top_k,
            M=args.M,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
            space=args.space,
            output_dir=method_output_dir,
            save_index=args.save_index,
        )
        result.pop("result_file", None)
        result.pop("index_file", None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.method == "hybrid":
        processed_data_dir = args.processed_data_dir or vector_store.parent
        bm25_store_dir = args.bm25_store_dir or processed_data_dir / "bm25_store"
        result = run_hybrid_query(
            corpus_chunks_path=processed_data_dir / "corpus_chunks.jsonl",
            queries_path=processed_data_dir / "queries.jsonl",
            bm25_store_dir=bm25_store_dir,
            corpus_embeddings_path=vector_store / "corpus_embeddings.npy",
            corpus_metadata_path=vector_store / "corpus_metadata.jsonl",
            query_embeddings_path=vector_store / "query_embeddings.npy",
            query_metadata_path=vector_store / "query_metadata.jsonl",
            query_id=args.query_id,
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
            output_dir=method_output_dir,
            force_rebuild_bm25=args.rebuild_bm25_index,
        )
        result.pop("result_file", None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.method == "brute_force":
        executable = args.bruteforce_exe
        if not executable.exists():
            raise FileNotFoundError(
                f"Missing native executable {executable}. Run python scripts/build_cpp.py first."
            )
        command = [
            str(executable),
            "--corpus-embeddings",
            str(vector_store / "corpus_embeddings.npy"),
            "--corpus-metadata",
            str(vector_store / "corpus_metadata.jsonl"),
            "--query-embeddings",
            str(vector_store / "query_embeddings.npy"),
            "--query-metadata",
            str(vector_store / "query_metadata.jsonl"),
            "--output-dir",
            str(method_output_dir),
            "--query-id",
            args.query_id,
            "--top-k",
            str(args.top_k),
        ]
    else:
        executable = args.single_ann_exe
        if not executable.exists():
            raise FileNotFoundError(
                f"Missing native executable {executable}. Run python scripts/build_cpp.py first."
            )
        command = [
            str(executable),
            "--corpus-embeddings",
            str(vector_store / "corpus_embeddings.npy"),
            "--corpus-metadata",
            str(vector_store / "corpus_metadata.jsonl"),
            "--query-embeddings",
            str(vector_store / "query_embeddings.npy"),
            "--query-metadata",
            str(vector_store / "query_metadata.jsonl"),
            "--output-dir",
            str(method_output_dir),
            "--query-id",
            args.query_id,
            "--top-k",
            str(args.top_k),
            "--max-degree",
            str(args.max_degree),
            "--build-ef",
            str(args.build_ef),
            "--search-ef",
            str(args.search_ef),
            "--warmup-bruteforce",
            str(args.warmup_bruteforce),
            "--build-progress-interval",
            str(args.build_progress_interval),
        ]

    result = subprocess.run(
        command,
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)

    result_path = method_output_dir / f"query_{args.query_id}_top{args.top_k}.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
