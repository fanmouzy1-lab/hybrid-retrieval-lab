from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.embedding import (
    BGE_ZH_QUERY_INSTRUCTION,
    vectorize_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 MedicalRetrieval 正式向量化。")
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "corpus_chunks.jsonl",
        help="预处理后的文档 chunk 文件",
    )
    parser.add_argument(
        "--queries-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "queries.jsonl",
        help="预处理后的 query 文件",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store",
        help="向量化输出目录",
    )
    parser.add_argument(
        "--backend",
        choices=["hashing", "sentence_transformer"],
        default="sentence_transformer",
        help="向量化后端",
    )
    parser.add_argument(
        "--model-name",
        default="BAAI/bge-small-zh-v1.5",
        help="正式 embedding 模型名称",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=256,
        help="hashing 后端的向量维度",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="批量编码大小",
    )
    parser.add_argument(
        "--query-instruction",
        default=BGE_ZH_QUERY_INSTRUCTION,
        help="query 编码时使用的检索指令前缀",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地缓存模型，不联网下载",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="手动指定设备，例如 cpu 或 cuda",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=50,
        help="每处理多少个 batch 打印一次进度",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = vectorize_dataset(
        chunks_path=args.chunks_path,
        queries_path=args.queries_path,
        output_dir=args.output_dir,
        backend=args.backend,
        model_name=args.model_name,
        dim=args.dim,
        batch_size=args.batch_size,
        query_instruction=args.query_instruction,
        local_files_only=args.local_files_only,
        device=args.device,
        progress_interval=args.progress_interval,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
