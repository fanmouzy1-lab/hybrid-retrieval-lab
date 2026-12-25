from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval import prepare_medical_retrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载并预处理 MedicalRetrieval 数据集。")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "medical_retrieval",
        help="原始数据目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval",
        help="预处理输出目录",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=220,
        help="单个 chunk 的最大字符数",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=40,
        help="相邻 chunk 的重叠字符数",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="跳过下载步骤，直接使用本地 parquet 文件",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用 Hugging Face 本地缓存，不联网",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="强制重新下载数据文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = prepare_medical_retrieval(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        download=not args.skip_download,
        local_files_only=args.local_files_only,
        force_download=args.force_download,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
