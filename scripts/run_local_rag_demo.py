from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.local_rag import DEFAULT_LLM_MODEL, LocalRAGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地 Hybrid/BM25/HNSW + Qwen 最小 RAG 演示。")
    parser.add_argument(
        "--method",
        choices=["bm25", "hnsw", "hybrid"],
        default="hybrid",
        help="检索方法。",
    )
    parser.add_argument(
        "--query-id",
        help="使用数据集内已有 query_id。",
    )
    parser.add_argument(
        "--question",
        help="自由输入问题文本；与 --query-id 二选一。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="最终返回的 top-k 证据数。",
    )
    parser.add_argument(
        "--processed-data-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval",
        help="预处理数据目录。",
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
        default=None,
        help="BM25 倒排索引目录。",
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
        "--bm25-top-k",
        type=int,
        default=20,
        help="Hybrid 融合时 BM25 候选集大小。",
    )
    parser.add_argument(
        "--hnsw-top-k",
        type=int,
        default=20,
        help="Hybrid 融合时 HNSW 候选集大小。",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=20,
        help="RRF 平滑常数。",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=1.0,
        help="Hybrid 中 BM25 分支权重。",
    )
    parser.add_argument(
        "--hnsw-weight",
        type=float,
        default=2.0,
        help="Hybrid 中 HNSW 分支权重。",
    )
    parser.add_argument(
        "--hnsw-anchor-k",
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
        "--model-name",
        default=DEFAULT_LLM_MODEL,
        help="本地生成模型名称。",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="生成模型设备；默认自动选择 cuda/cpu。",
    )
    parser.add_argument(
        "--embedding-device",
        default=None,
        help="检索 embedding 设备；默认沿用 sentence-transformers 默认策略。",
    )
    parser.add_argument(
        "--allow-remote-files",
        action="store_true",
        help="允许从 Hugging Face 拉取生成模型；默认只使用本地缓存。",
    )
    parser.add_argument(
        "--max-context-chunks",
        type=int,
        default=3,
        help="最多送入生成模型的证据条数。",
    )
    parser.add_argument(
        "--max-chars-per-chunk",
        type=int,
        default=220,
        help="每条证据最多保留的字符数。",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="生成最大新 token 数。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="生成温度。",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="生成 top-p。",
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="只做检索，不调用生成模型。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="输出完整 JSON。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = LocalRAGPipeline(
        processed_data_dir=args.processed_data_dir,
        vector_store_dir=args.vector_store_dir,
        bm25_store_dir=args.bm25_store_dir,
        llm_model_name=args.model_name,
        llm_device=args.device,
        llm_local_files_only=not args.allow_remote_files,
        embedding_device=args.embedding_device,
    )

    if args.retrieve_only:
        retrieval_result = pipeline.retrieve(
            method=args.method,
            top_k=args.top_k,
            query_id=args.query_id,
            question=args.question,
            bm25_k1=args.bm25_k1,
            bm25_b=args.bm25_b,
            bm25_top_k=args.bm25_top_k,
            hnsw_top_k=args.hnsw_top_k,
            rrf_k=args.rrf_k,
            bm25_weight=args.bm25_weight,
            hnsw_weight=args.hnsw_weight,
            hnsw_anchor_k=args.hnsw_anchor_k,
            hnsw_M=args.M,
            hnsw_ef_construction=args.ef_construction,
            hnsw_ef_search=args.ef_search,
        )
        payload = {"question": retrieval_result.query_text, "retrieval": retrieval_result}
        if args.json:
            print(json.dumps(_serialize_payload(payload), ensure_ascii=False, indent=2))
            return
        _print_retrieval_only(payload)
        return

    payload = pipeline.answer_question(
        method=args.method,
        top_k=args.top_k,
        query_id=args.query_id,
        question=args.question,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        bm25_top_k=args.bm25_top_k,
        hnsw_top_k=args.hnsw_top_k,
        rrf_k=args.rrf_k,
        bm25_weight=args.bm25_weight,
        hnsw_weight=args.hnsw_weight,
        hnsw_anchor_k=args.hnsw_anchor_k,
        hnsw_M=args.M,
        hnsw_ef_construction=args.ef_construction,
        hnsw_ef_search=args.ef_search,
        max_context_chunks=args.max_context_chunks,
        max_chars_per_chunk=args.max_chars_per_chunk,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    _print_human_readable(payload)


def _serialize_payload(payload: dict[str, object]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in payload.items():
        if is_dataclass(value):
            output[key] = asdict(value)
        else:
            output[key] = value
    return output


def _print_retrieval_only(payload: dict[str, object]) -> None:
    retrieval = payload["retrieval"]
    print(f"问题: {payload['question']}")
    print(f"检索方法: {retrieval.method}")
    print(f"检索耗时: {retrieval.query_seconds:.6f} s")
    print("")
    print("证据:")
    for hit in retrieval.hits:
        text = " ".join(str(hit.text).split())
        print(
            f"[{hit.rank}] score={hit.score:.6f} doc_id={hit.doc_id} chunk_id={hit.chunk_id} title={hit.title}"
        )
        print(text)
        print("")


def _print_human_readable(payload: dict[str, object]) -> None:
    retrieval = payload["retrieval"]
    generation = payload["generation"]

    print(f"问题: {payload['question']}")
    print(f"检索方法: {payload['method']}")
    print(f"检索耗时: {retrieval['query_seconds']:.6f} s")
    print(f"生成模型: {generation['model_name']} on {generation['device']}")
    print(f"生成耗时: {generation['generation_seconds']:.6f} s")
    print("")
    print("回答:")
    print(generation["answer"])
    print("")
    print("参考证据:")
    for item in generation["references"]:
        print(
            f"[{item['rank']}] score={item['score']:.6f} doc_id={item['doc_id']} chunk_id={item['chunk_id']} title={item['title']}"
        )
        print(item["text"])
        print("")


if __name__ == "__main__":
    main()
