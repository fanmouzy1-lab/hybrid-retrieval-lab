from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from time import perf_counter
from typing import Any

from .bm25_search import BM25Retriever, TOKENIZER_NAME
from .hnsw_search import HNSWRetriever


@dataclass(slots=True)
class SearchHit:
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    title: str
    source: str
    source_path: str
    paragraph_id: int
    chunk_index: int
    text: str
    bm25_rank: int | None
    bm25_score: float | None
    bm25_support_count: int
    hnsw_rank: int | None
    hnsw_score: float | None
    hnsw_support_count: int
    rrf_score: float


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


def run_hybrid_query(
    *,
    corpus_chunks_path: str | Path,
    queries_path: str | Path,
    bm25_store_dir: str | Path,
    corpus_embeddings_path: str | Path,
    corpus_metadata_path: str | Path,
    query_embeddings_path: str | Path,
    query_metadata_path: str | Path,
    query_id: str,
    top_k: int = 5,
    bm25_top_k: int = 20,
    hnsw_top_k: int = 20,
    rrf_k: int = 20,
    bm25_weight: float = 1.0,
    hnsw_weight: float = 2.0,
    hnsw_anchor_k: int = 4,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    hnsw_M: int = 16,
    hnsw_ef_construction: int = 200,
    hnsw_ef_search: int = 200,
    hnsw_space: str = "cosine",
    output_dir: str | Path | None = None,
    force_rebuild_bm25: bool = False,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    retriever = HybridRetriever.load(
        corpus_chunks_path=corpus_chunks_path,
        queries_path=queries_path,
        bm25_store_dir=bm25_store_dir,
        corpus_embeddings_path=corpus_embeddings_path,
        corpus_metadata_path=corpus_metadata_path,
        query_embeddings_path=query_embeddings_path,
        query_metadata_path=query_metadata_path,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        hnsw_space=hnsw_space,
        force_rebuild_bm25=force_rebuild_bm25,
    )
    retriever.build_hnsw(M=hnsw_M, ef_construction=hnsw_ef_construction)
    result = retriever.search_by_query_id(
        query_id=query_id,
        top_k=top_k,
        bm25_top_k=bm25_top_k,
        hnsw_top_k=hnsw_top_k,
        rrf_k=rrf_k,
        bm25_weight=bm25_weight,
        hnsw_weight=hnsw_weight,
        hnsw_anchor_k=hnsw_anchor_k,
        ef_search=hnsw_ef_search,
    )

    output_path = None
    if output_dir is not None:
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        output_path = output_root / f"query_{query_id}_top{top_k}.json"
        _write_result_json(result, output_path)

    payload = asdict(result)
    if output_path is not None:
        payload["result_file"] = str(output_path)
    return payload


def run_hybrid_batch(
    *,
    corpus_chunks_path: str | Path,
    queries_path: str | Path,
    bm25_store_dir: str | Path,
    corpus_embeddings_path: str | Path,
    corpus_metadata_path: str | Path,
    query_embeddings_path: str | Path,
    query_metadata_path: str | Path,
    query_ids: list[str],
    top_k: int = 5,
    bm25_top_k: int = 20,
    hnsw_top_k: int = 20,
    rrf_k: int = 20,
    bm25_weight: float = 1.0,
    hnsw_weight: float = 2.0,
    hnsw_anchor_k: int = 4,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    hnsw_M: int = 16,
    hnsw_ef_construction: int = 200,
    hnsw_ef_search: int = 200,
    hnsw_space: str = "cosine",
    output_dir: str | Path | None = None,
    force_rebuild_bm25: bool = False,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if not query_ids:
        raise ValueError("query_ids must not be empty")

    retriever = HybridRetriever.load(
        corpus_chunks_path=corpus_chunks_path,
        queries_path=queries_path,
        bm25_store_dir=bm25_store_dir,
        corpus_embeddings_path=corpus_embeddings_path,
        corpus_metadata_path=corpus_metadata_path,
        query_embeddings_path=query_embeddings_path,
        query_metadata_path=query_metadata_path,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        hnsw_space=hnsw_space,
        force_rebuild_bm25=force_rebuild_bm25,
    )
    retriever.build_hnsw(M=hnsw_M, ef_construction=hnsw_ef_construction)

    output_root = Path(output_dir) if output_dir is not None else None
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    query_seconds_list: list[float] = []
    for query_id in query_ids:
        result = retriever.search_by_query_id(
            query_id=query_id,
            top_k=top_k,
            bm25_top_k=bm25_top_k,
            hnsw_top_k=hnsw_top_k,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            hnsw_weight=hnsw_weight,
            hnsw_anchor_k=hnsw_anchor_k,
            ef_search=hnsw_ef_search,
        )
        payload = asdict(result)
        if output_root is not None:
            result_path = output_root / f"query_{query_id}_top{top_k}.json"
            _write_result_json(result, result_path)
            payload["result_file"] = str(result_path)
        results.append(payload)
        query_seconds_list.append(float(result.query_seconds))

    return {
        "method": "hybrid",
        "space": "hybrid",
        "query_count": len(query_ids),
        "top_k": top_k,
        "method_params": {
            "bm25_top_k": bm25_top_k,
            "hnsw_top_k": hnsw_top_k,
            "rrf_k": rrf_k,
            "bm25_weight": bm25_weight,
            "hnsw_weight": hnsw_weight,
            "hnsw_anchor_k": hnsw_anchor_k,
            "bm25_k1": bm25_k1,
            "bm25_b": bm25_b,
            "bm25_tokenizer": TOKENIZER_NAME,
            "hnsw_M": hnsw_M,
            "hnsw_ef_construction": hnsw_ef_construction,
            "hnsw_ef_search": hnsw_ef_search,
            "hnsw_space": hnsw_space,
        },
        "build_seconds": retriever.build_seconds,
        "avg_query_seconds": round(statistics.mean(query_seconds_list), 6),
        "query_seconds_list": [round(item, 6) for item in query_seconds_list],
        "results": results,
    }


class HybridRetriever:
    def __init__(
        self,
        *,
        bm25_retriever: BM25Retriever,
        hnsw_retriever: HNSWRetriever,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.hnsw_retriever = hnsw_retriever
        self.build_seconds = 0.0

    @classmethod
    def load(
        cls,
        *,
        corpus_chunks_path: str | Path,
        queries_path: str | Path,
        bm25_store_dir: str | Path,
        corpus_embeddings_path: str | Path,
        corpus_metadata_path: str | Path,
        query_embeddings_path: str | Path,
        query_metadata_path: str | Path,
        bm25_k1: float,
        bm25_b: float,
        hnsw_space: str,
        force_rebuild_bm25: bool,
    ) -> "HybridRetriever":
        bm25_retriever = BM25Retriever.load_or_build(
            corpus_chunks_path=corpus_chunks_path,
            queries_path=queries_path,
            bm25_store_dir=bm25_store_dir,
            k1=bm25_k1,
            b=bm25_b,
            force_rebuild=force_rebuild_bm25,
        )
        hnsw_retriever = HNSWRetriever.load(
            corpus_embeddings_path=corpus_embeddings_path,
            corpus_metadata_path=corpus_metadata_path,
            query_embeddings_path=query_embeddings_path,
            query_metadata_path=query_metadata_path,
            space=hnsw_space,
        )
        return cls(
            bm25_retriever=bm25_retriever,
            hnsw_retriever=hnsw_retriever,
        )

    def build_hnsw(self, *, M: int = 16, ef_construction: int = 200) -> None:
        self.hnsw_retriever.build(M=M, ef_construction=ef_construction)
        self.build_seconds = round(
            self.bm25_retriever.build_seconds + self.hnsw_retriever.build_seconds,
            6,
        )

    def search_by_query_id(
        self,
        *,
        query_id: str,
        top_k: int = 5,
        bm25_top_k: int = 20,
        hnsw_top_k: int = 20,
        rrf_k: int = 20,
        bm25_weight: float = 1.0,
        hnsw_weight: float = 2.0,
        hnsw_anchor_k: int = 4,
        ef_search: int = 200,
    ) -> SearchResult:
        if self.hnsw_retriever.index is None:
            raise RuntimeError("HNSW index has not been built; call build_hnsw() first")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if bm25_top_k <= 0 or hnsw_top_k <= 0:
            raise ValueError("bm25_top_k and hnsw_top_k must be greater than 0")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0")
        if bm25_weight <= 0.0 or hnsw_weight <= 0.0:
            raise ValueError("bm25_weight and hnsw_weight must be greater than 0")
        if hnsw_anchor_k < 0:
            raise ValueError("hnsw_anchor_k must be greater than or equal to 0")

        start = perf_counter()
        bm25_result = self.bm25_retriever.search_by_query_id(
            query_id=query_id,
            top_k=bm25_top_k,
        )
        hnsw_result = self.hnsw_retriever.search_by_query_id(
            query_id=query_id,
            top_k=hnsw_top_k,
            ef_search=ef_search,
        )
        hits = self._fuse_hits(
            bm25_hits=bm25_result.hits,
            hnsw_hits=hnsw_result.hits,
            top_k=top_k,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            hnsw_weight=hnsw_weight,
            hnsw_anchor_k=hnsw_anchor_k,
        )
        query_seconds = round(perf_counter() - start, 6)

        return SearchResult(
            method="hybrid",
            query_id=bm25_result.query_id,
            query_text=bm25_result.query_text,
            top_k=top_k,
            space="hybrid",
            method_params={
                "fusion": "doc_weighted_rrf_anchor",
                "rrf_k": rrf_k,
                "bm25_top_k": bm25_top_k,
                "hnsw_top_k": hnsw_top_k,
                "bm25_weight": bm25_weight,
                "hnsw_weight": hnsw_weight,
                "hnsw_anchor_k": hnsw_anchor_k,
                "bm25_k1": self.bm25_retriever.k1,
                "bm25_b": self.bm25_retriever.b,
                "bm25_tokenizer": TOKENIZER_NAME,
                "hnsw_M": self.hnsw_retriever.M,
                "hnsw_ef_construction": self.hnsw_retriever.ef_construction,
                "hnsw_ef_search": ef_search,
                "hnsw_space": self.hnsw_retriever.space,
                "bm25_query_seconds": bm25_result.query_seconds,
                "hnsw_query_seconds": hnsw_result.query_seconds,
            },
            build_seconds=self.build_seconds,
            query_seconds=query_seconds,
            hit_count=len(hits),
            hits=hits,
        )

    def _fuse_hits(
        self,
        *,
        bm25_hits: list[Any],
        hnsw_hits: list[Any],
        top_k: int,
        rrf_k: int,
        bm25_weight: float,
        hnsw_weight: float,
        hnsw_anchor_k: int,
    ) -> list[SearchHit]:
        fused_docs: dict[str, dict[str, Any]] = {}
        hnsw_doc_order: list[str] = []
        seen_hnsw_docs: set[str] = set()

        for hit in bm25_hits:
            doc_id = str(hit.doc_id)
            item = fused_docs.setdefault(doc_id, _init_fused_item(doc_id))
            item["bm25_support_count"] += 1
            item["rrf_score"] += bm25_weight / (rrf_k + int(hit.rank))
            if item["bm25_rank"] is None or int(hit.rank) < int(item["bm25_rank"]):
                item["bm25_rank"] = int(hit.rank)
                item["bm25_score"] = float(hit.score)
                item["bm25_hit"] = _to_hit_view(hit)

        for hit in hnsw_hits:
            doc_id = str(hit.doc_id)
            item = fused_docs.setdefault(doc_id, _init_fused_item(doc_id))
            item["hnsw_support_count"] += 1
            item["rrf_score"] += hnsw_weight / (rrf_k + int(hit.rank))
            if item["hnsw_rank"] is None or int(hit.rank) < int(item["hnsw_rank"]):
                item["hnsw_rank"] = int(hit.rank)
                item["hnsw_score"] = float(hit.score)
                item["hnsw_hit"] = _to_hit_view(hit)
            if doc_id not in seen_hnsw_docs:
                seen_hnsw_docs.add(doc_id)
                hnsw_doc_order.append(doc_id)

        anchor_doc_ids: list[str] = []
        for doc_id in hnsw_doc_order:
            if len(anchor_doc_ids) >= min(hnsw_anchor_k, top_k):
                break
            anchor_doc_ids.append(doc_id)

        anchor_doc_set = set(anchor_doc_ids)
        ranked_tail = sorted(
            (item for doc_id, item in fused_docs.items() if doc_id not in anchor_doc_set),
            key=lambda item: (
                -float(item["rrf_score"]),
                item["hnsw_rank"] if item["hnsw_rank"] is not None else 10**9,
                item["bm25_rank"] if item["bm25_rank"] is not None else 10**9,
                str(item["doc_id"]),
            ),
        )

        ranked_items = [fused_docs[doc_id] for doc_id in anchor_doc_ids] + ranked_tail
        ranked_items = ranked_items[:top_k]

        hits: list[SearchHit] = []
        for rank, item in enumerate(ranked_items, start=1):
            representative = _pick_representative_hit(item)
            hits.append(
                SearchHit(
                    rank=rank,
                    score=round(float(item["rrf_score"]), 6),
                    chunk_id=str(representative["chunk_id"]),
                    doc_id=str(item["doc_id"]),
                    title=str(representative["title"]),
                    source=str(representative["source"]),
                    source_path=str(representative["source_path"]),
                    paragraph_id=int(representative["paragraph_id"]),
                    chunk_index=int(representative["chunk_index"]),
                    text=str(representative["text"]),
                    bm25_rank=item["bm25_rank"],
                    bm25_score=round(float(item["bm25_score"]), 6)
                    if item["bm25_score"] is not None
                    else None,
                    bm25_support_count=int(item["bm25_support_count"]),
                    hnsw_rank=item["hnsw_rank"],
                    hnsw_score=round(float(item["hnsw_score"]), 6)
                    if item["hnsw_score"] is not None
                    else None,
                    hnsw_support_count=int(item["hnsw_support_count"]),
                    rrf_score=round(float(item["rrf_score"]), 6),
                )
            )
        return hits


def _init_fused_item(doc_id: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "bm25_rank": None,
        "bm25_score": None,
        "bm25_support_count": 0,
        "bm25_hit": None,
        "hnsw_rank": None,
        "hnsw_score": None,
        "hnsw_support_count": 0,
        "hnsw_hit": None,
        "rrf_score": 0.0,
    }


def _to_hit_view(hit: Any) -> dict[str, Any]:
    return {
        "chunk_id": str(hit.chunk_id),
        "title": str(hit.title),
        "source": str(hit.source),
        "source_path": str(hit.source_path),
        "paragraph_id": int(hit.paragraph_id),
        "chunk_index": int(hit.chunk_index),
        "text": str(hit.text),
    }


def _pick_representative_hit(item: dict[str, Any]) -> dict[str, Any]:
    if item["hnsw_hit"] is not None:
        return dict(item["hnsw_hit"])
    if item["bm25_hit"] is not None:
        return dict(item["bm25_hit"])
    raise RuntimeError("fused doc item does not contain any representative hit")


def _write_result_json(result: SearchResult, output_path: Path) -> None:
    output_path.write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
