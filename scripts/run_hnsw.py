from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.hnsw_search import run_hnsw_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 HNSW 检索主流程。")
    parser.add_argument(
        "--corpus-embeddings",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store" / "corpus_embeddings.npy",
        help="文档向量文件",
    )
    parser.add_argument(
        "--corpus-metadata",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store" / "corpus_metadata.jsonl",
        help="文档元数据文件",
    )
    parser.add_argument(
        "--query-embeddings",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store" / "query_embeddings.npy",
        help="query 向量文件",
    )
    parser.add_argument(
        "--query-metadata",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store" / "query_metadata.jsonl",
        help="query 元数据文件",
    )
    parser.add_argument(
        "--query-id",
        required=True,
        help="要检索的 query_id",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="返回前 k 个结果",
    )
    parser.add_argument(
        "--M",
        type=int,
        default=16,
        help="HNSW 参数 M",
    )
    parser.add_argument(
        "--ef-construction",
        type=int,
        default=200,
        help="HNSW 参数 efConstruction",
    )
    parser.add_argument(
        "--ef-search",
        type=int,
        default=50,
        help="HNSW 参数 efSearch",
    )
    parser.add_argument(
        "--space",
        choices=["cosine", "l2", "ip"],
        default="cosine",
        help="HNSW 距离空间",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "hnsw_runs",
        help="结果输出目录",
    )
    parser.add_argument(
        "--save-index",
        action="store_true",
        help="保存构建后的 HNSW 索引文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_hnsw_query(
        corpus_embeddings_path=args.corpus_embeddings,
        corpus_metadata_path=args.corpus_metadata,
        query_embeddings_path=args.query_embeddings,
        query_metadata_path=args.query_metadata,
        query_id=args.query_id,
        top_k=args.top_k,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        space=args.space,
        output_dir=args.output_dir,
        save_index=args.save_index,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
