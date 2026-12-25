from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from time import perf_counter
from typing import Any

import numpy as np

from .embedding import load_jsonl_records


@dataclass(slots=True)
class SearchHit:
    rank: int
    score: float
    distance: float
    chunk_id: str
    doc_id: str
    title: str
    source: str
    source_path: str
    paragraph_id: int
    chunk_index: int
    text: str


@dataclass(slots=True)
class SearchResult:
    method: str
    query_id: str
    query_text: str
    top_k: int
    space: str
    method_params: dict[str, Any]
    build_seconds: float
    query_seconds: float
    hit_count: int
    hits: list[SearchHit]


def _write_result_json(result: SearchResult, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def run_hnsw_query(
    *,
    corpus_embeddings_path: str | Path,
    corpus_metadata_path: str | Path,
    query_embeddings_path: str | Path,
    query_metadata_path: str | Path,
    query_id: str,
    top_k: int = 5,
    M: int = 16,
    ef_construction: int = 200,
    ef_search: int = 50,
    space: str = "cosine",
    output_dir: str | Path | None = None,
    save_index: bool = False,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    retriever = HNSWRetriever.load(
        corpus_embeddings_path=corpus_embeddings_path,
        corpus_metadata_path=corpus_metadata_path,
        query_embeddings_path=query_embeddings_path,
        query_metadata_path=query_metadata_path,
        space=space,
    )
    retriever.build(M=M, ef_construction=ef_construction)
    result = retriever.search_by_query_id(
        query_id=query_id,
        top_k=top_k,
        ef_search=ef_search,
    )

    output_path = None
    index_path = None
    if output_dir is not None:
        output_root = Path(output_dir)
        output_path = output_root / f"query_{query_id}_top{top_k}.json"
        _write_result_json(result, output_path)
        if save_index:
            index_path = output_root / f"hnsw_index_M{M}_efC{ef_construction}.bin"
            retriever.save_index(index_path)

    payload = asdict(result)
    if output_path is not None:
        payload["result_file"] = str(output_path)
    if index_path is not None:
        payload["index_file"] = str(index_path)
    return payload


def run_hnsw_batch(
    *,
    corpus_embeddings_path: str | Path,
    corpus_metadata_path: str | Path,
    query_embeddings_path: str | Path,
    query_metadata_path: str | Path,
    query_ids: list[str],
    top_k: int = 5,
    M: int = 16,
    ef_construction: int = 200,
    ef_search: int = 50,
    space: str = "cosine",
    output_dir: str | Path | None = None,
    save_index: bool = False,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")
    if not query_ids:
        raise ValueError("query_ids 不能为空")

    retriever = HNSWRetriever.load(
        corpus_embeddings_path=corpus_embeddings_path,
        corpus_metadata_path=corpus_metadata_path,
        query_embeddings_path=query_embeddings_path,
        query_metadata_path=query_metadata_path,
        space=space,
    )
    retriever.build(M=M, ef_construction=ef_construction)

    output_root = Path(output_dir) if output_dir is not None else None
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    query_seconds_list: list[float] = []
    for query_id in query_ids:
        result = retriever.search_by_query_id(
            query_id=query_id,
            top_k=top_k,
            ef_search=ef_search,
        )
        payload = asdict(result)
        if output_root is not None:
            result_path = output_root / f"query_{query_id}_top{top_k}.json"
            _write_result_json(result, result_path)
            payload["result_file"] = str(result_path)
        results.append(payload)
        query_seconds_list.append(float(result.query_seconds))

    index_path = None
    if output_root is not None and save_index:
        index_path = output_root / f"hnsw_index_M{M}_efC{ef_construction}.bin"
        retriever.save_index(index_path)

    batch_payload: dict[str, Any] = {
        "method": "hnsw",
        "space": space,
        "query_count": len(query_ids),
        "top_k": top_k,
        "method_params": {
            "M": M,
            "ef_construction": ef_construction,
            "ef_search": ef_search,
        },
        "build_seconds": retriever.build_seconds,
        "avg_query_seconds": round(statistics.mean(query_seconds_list), 6),
        "query_seconds_list": [round(item, 6) for item in query_seconds_list],
        "results": results,
    }
    if index_path is not None:
        batch_payload["index_file"] = str(index_path)
    return batch_payload


class HNSWRetriever:
    def __init__(
        self,
        *,
        corpus_embeddings: np.ndarray,
        corpus_metadata: list[dict[str, Any]],
        query_embeddings: np.ndarray,
        query_metadata: list[dict[str, Any]],
        space: str = "cosine",
    ) -> None:
        self.hnswlib = _import_hnswlib()
        self.space = space
        self.corpus_embeddings = corpus_embeddings
        self.corpus_metadata = corpus_metadata
        self.query_embeddings = query_embeddings
        self.query_metadata = query_metadata
        self.query_lookup = {
            str(record["query_id"]): record for record in query_metadata
        }
        self.index = None
        self.build_seconds = 0.0
        self.M = 0
        self.ef_construction = 0

    @classmethod
    def load(
        cls,
        *,
        corpus_embeddings_path: str | Path,
        corpus_metadata_path: str | Path,
        query_embeddings_path: str | Path,
        query_metadata_path: str | Path,
        space: str = "cosine",
    ) -> "HNSWRetriever":
        corpus_embeddings = np.load(corpus_embeddings_path, mmap_mode="r")
        query_embeddings = np.load(query_embeddings_path, mmap_mode="r")
        corpus_metadata = load_jsonl_records(corpus_metadata_path)
        query_metadata = load_jsonl_records(query_metadata_path)

        if len(corpus_embeddings) != len(corpus_metadata):
            raise ValueError("语料向量数量与语料元数据数量不一致")
        if len(query_embeddings) != len(query_metadata):
            raise ValueError("query 向量数量与 query 元数据数量不一致")

        return cls(
            corpus_embeddings=corpus_embeddings,
            corpus_metadata=corpus_metadata,
            query_embeddings=query_embeddings,
            query_metadata=query_metadata,
            space=space,
        )

    def build(self, *, M: int = 16, ef_construction: int = 200) -> None:
        dim = int(self.corpus_embeddings.shape[1])
        item_count = int(self.corpus_embeddings.shape[0])

        index = self.hnswlib.Index(space=self.space, dim=dim)
        start = perf_counter()
        index.init_index(
            max_elements=item_count,
            ef_construction=ef_construction,
            M=M,
        )
        index.add_items(self.corpus_embeddings, np.arange(item_count))
        self.build_seconds = round(perf_counter() - start, 6)
        self.index = index
        self.M = M
        self.ef_construction = ef_construction

    def search_by_query_id(
        self,
        *,
        query_id: str,
        top_k: int = 5,
        ef_search: int = 50,
    ) -> SearchResult:
        if self.index is None:
            raise RuntimeError("索引尚未构建，请先执行 build()")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        record = self.query_lookup.get(str(query_id))
        if record is None:
            raise KeyError(f"未找到 query_id={query_id}")

        query_vector = self.query_embeddings[int(record["vector_row_id"])]
        candidate_count = min(top_k, self.index.get_current_count())
        if candidate_count == 0:
            raise ValueError("The HNSW index is empty")
        self.index.set_ef(max(ef_search, candidate_count))
        start = perf_counter()
        labels, distances = self.index.knn_query(query_vector, k=candidate_count)
        query_seconds = round(perf_counter() - start, 6)
        hits = self._build_hits(labels[0], distances[0])

        return SearchResult(
            method="hnsw",
            query_id=str(record["query_id"]),
            query_text=str(record["text"]),
            top_k=top_k,
            space=self.space,
            method_params={
                "M": self.M,
                "ef_construction": self.ef_construction,
                "ef_search": ef_search,
            },
            build_seconds=self.build_seconds,
            query_seconds=query_seconds,
            hit_count=len(hits),
            hits=hits,
        )

    def save_index(self, path: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("索引尚未构建，请先执行 build()")
        self.index.save_index(str(path))

    def _build_hits(self, labels: np.ndarray, distances: np.ndarray) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for rank, (label, distance) in enumerate(zip(labels, distances), start=1):
            metadata = self.corpus_metadata[int(label)]
            hits.append(
                SearchHit(
                    rank=rank,
                    score=round(_distance_to_score(float(distance), self.space), 6),
                    distance=round(float(distance), 6),
                    chunk_id=str(metadata["chunk_id"]),
                    doc_id=str(metadata["doc_id"]),
                    title=str(metadata["title"]),
                    source=str(metadata["source"]),
                    source_path=str(metadata["source_path"]),
                    paragraph_id=int(metadata["paragraph_id"]),
                    chunk_index=int(metadata["chunk_index"]),
                    text=str(metadata["text"]),
                )
            )
        return hits


def _distance_to_score(distance: float, space: str) -> float:
    if space == "cosine":
        return 1.0 - distance
    if space == "l2":
        return -distance
    if space == "ip":
        return distance
    return -distance


def _import_hnswlib():
    try:
        import hnswlib
    except ImportError as exc:
        raise RuntimeError(
            "当前环境未安装 hnswlib。请先在虚拟环境中执行："
            " python -m pip install hnswlib"
        ) from exc
    return hnswlib
