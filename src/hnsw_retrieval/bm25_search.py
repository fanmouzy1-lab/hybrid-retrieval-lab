from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import pickle
from pathlib import Path
import statistics
from time import perf_counter
from typing import Any
import re
import unicodedata

from .embedding import load_jsonl_records

TOKENIZER_NAME = "zh_bigram_ascii_v1"


@dataclass(slots=True)
class BM25DocRecord:
    doc_row_id: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    source_path: str
    paragraph_id: int
    chunk_index: int
    text: str
    char_count: int
    doc_len: int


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


def run_bm25_query(
    *,
    corpus_chunks_path: str | Path,
    queries_path: str | Path,
    bm25_store_dir: str | Path,
    query_id: str,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
    output_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    retriever = BM25Retriever.load_or_build(
        corpus_chunks_path=corpus_chunks_path,
        queries_path=queries_path,
        bm25_store_dir=bm25_store_dir,
        k1=k1,
        b=b,
        force_rebuild=force_rebuild,
    )
    result = retriever.search_by_query_id(query_id=query_id, top_k=top_k)

    output_path = None
    if output_dir is not None:
        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        output_path = output_root / f"query_{query_id}_top{top_k}.json"
        _write_result_json(result, output_path)

    payload = asdict(result)
    payload["bm25_store_dir"] = str(Path(bm25_store_dir))
    if output_path is not None:
        payload["result_file"] = str(output_path)
    return payload


def run_bm25_batch(
    *,
    corpus_chunks_path: str | Path,
    queries_path: str | Path,
    bm25_store_dir: str | Path,
    query_ids: list[str],
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
    output_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k 蹇呴』澶т簬 0")
    if not query_ids:
        raise ValueError("query_ids 涓嶈兘涓虹┖")

    retriever = BM25Retriever.load_or_build(
        corpus_chunks_path=corpus_chunks_path,
        queries_path=queries_path,
        bm25_store_dir=bm25_store_dir,
        k1=k1,
        b=b,
        force_rebuild=force_rebuild,
    )

    output_root = Path(output_dir) if output_dir is not None else None
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    query_seconds_list: list[float] = []
    for query_id in query_ids:
        result = retriever.search_by_query_id(query_id=query_id, top_k=top_k)
        payload = asdict(result)
        if output_root is not None:
            result_path = output_root / f"query_{query_id}_top{top_k}.json"
            _write_result_json(result, result_path)
            payload["result_file"] = str(result_path)
        results.append(payload)
        query_seconds_list.append(float(result.query_seconds))

    return {
        "method": "bm25",
        "space": "lexical",
        "query_count": len(query_ids),
        "top_k": top_k,
        "method_params": {
            "k1": k1,
            "b": b,
            "tokenizer": TOKENIZER_NAME,
        },
        "build_seconds": retriever.build_seconds,
        "avg_query_seconds": round(statistics.mean(query_seconds_list), 6),
        "query_seconds_list": [round(item, 6) for item in query_seconds_list],
        "results": results,
    }


class BM25Retriever:
    def __init__(
        self,
        *,
        postings: dict[str, tuple[array, array]],
        doc_store: list[dict[str, Any]],
        doc_lengths: array,
        query_lookup: dict[str, dict[str, Any]],
        avg_doc_len: float,
        build_seconds: float,
        k1: float,
        b: float,
    ) -> None:
        self.postings = postings
        self.doc_store = doc_store
        self.doc_lengths = doc_lengths
        self.query_lookup = query_lookup
        self.avg_doc_len = avg_doc_len
        self.build_seconds = build_seconds
        self.k1 = k1
        self.b = b
        self.doc_count = len(doc_store)

    @classmethod
    def load_or_build(
        cls,
        *,
        corpus_chunks_path: str | Path,
        queries_path: str | Path,
        bm25_store_dir: str | Path,
        k1: float = 1.5,
        b: float = 0.75,
        force_rebuild: bool = False,
    ) -> "BM25Retriever":
        corpus_path = Path(corpus_chunks_path)
        queries_path_obj = Path(queries_path)
        store_dir = Path(bm25_store_dir)
        store_files = _resolve_store_files(store_dir)

        if not force_rebuild and _store_ready(store_files):
            manifest = json.loads(store_files["manifest"].read_text(encoding="utf-8"))
            if _manifest_matches(
                manifest=manifest,
                corpus_chunks_path=corpus_path,
                queries_path=queries_path_obj,
            ):
                return cls._load_from_store(
                    store_files=store_files,
                    queries_path=queries_path_obj,
                    k1=k1,
                    b=b,
                )

        return cls._build_and_save(
            corpus_chunks_path=corpus_path,
            queries_path=queries_path_obj,
            store_files=store_files,
            k1=k1,
            b=b,
        )

    @classmethod
    def _load_from_store(
        cls,
        *,
        store_files: dict[str, Path],
        queries_path: Path,
        k1: float,
        b: float,
    ) -> "BM25Retriever":
        manifest = json.loads(store_files["manifest"].read_text(encoding="utf-8"))
        index_payload = pickle.loads(store_files["index"].read_bytes())
        doc_store = load_jsonl_records(store_files["doc_store"])
        query_lookup = _build_query_lookup(load_jsonl_records(queries_path))
        return cls(
            postings=index_payload["postings"],
            doc_store=doc_store,
            doc_lengths=index_payload["doc_lengths"],
            query_lookup=query_lookup,
            avg_doc_len=float(manifest["avg_doc_len"]),
            build_seconds=float(manifest.get("build_seconds", 0.0)),
            k1=k1,
            b=b,
        )

    @classmethod
    def _build_and_save(
        cls,
        *,
        corpus_chunks_path: Path,
        queries_path: Path,
        store_files: dict[str, Path],
        k1: float,
        b: float,
    ) -> "BM25Retriever":
        corpus_records = load_jsonl_records(corpus_chunks_path)
        query_lookup = _build_query_lookup(load_jsonl_records(queries_path))

        build_start = perf_counter()
        postings: dict[str, tuple[array, array]] = {}
        doc_store: list[BM25DocRecord] = []
        doc_lengths = array("I")
        doc_len_sum = 0

        for doc_row_id, record in enumerate(corpus_records):
            tokens = tokenize_text(str(record["text"]))
            token_counter = Counter(tokens)
            doc_len = sum(token_counter.values())
            doc_lengths.append(doc_len)
            doc_len_sum += doc_len

            doc_store.append(
                BM25DocRecord(
                    doc_row_id=doc_row_id,
                    chunk_id=str(record["chunk_id"]),
                    doc_id=str(record["doc_id"]),
                    title=str(record["title"]),
                    source=str(record["source"]),
                    source_path=str(record["source_path"]),
                    paragraph_id=int(record["paragraph_id"]),
                    chunk_index=int(record["chunk_index"]),
                    text=str(record["text"]),
                    char_count=int(record["char_count"]),
                    doc_len=doc_len,
                )
            )

            for term, tf in token_counter.items():
                doc_ids, tf_values = postings.setdefault(term, (array("I"), array("I")))
                doc_ids.append(doc_row_id)
                tf_values.append(tf)

        build_seconds = round(perf_counter() - build_start, 6)
        avg_doc_len = round(doc_len_sum / len(doc_store), 6) if doc_store else 0.0

        store_root = store_files["manifest"].parent
        store_root.mkdir(parents=True, exist_ok=True)
        _write_doc_store(store_files["doc_store"], doc_store)
        store_files["index"].write_bytes(
            pickle.dumps(
                {
                    "postings": postings,
                    "doc_lengths": doc_lengths,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )

        manifest = {
            "tokenizer_name": TOKENIZER_NAME,
            "corpus_chunks_path": str(corpus_chunks_path),
            "queries_path": str(queries_path),
            "doc_count": len(doc_store),
            "avg_doc_len": avg_doc_len,
            "build_seconds": build_seconds,
            "doc_store_file": str(store_files["doc_store"]),
            "index_file": str(store_files["index"]),
            "tokenizer_config": {
                "normalize": "NFKC + lowercase + whitespace collapse",
                "ascii_token": "contiguous alnum",
                "chinese_token": "bigram for multi-char segments; single char kept",
            },
        }
        store_files["manifest"].write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return cls(
            postings=postings,
            doc_store=[asdict(record) for record in doc_store],
            doc_lengths=doc_lengths,
            query_lookup=query_lookup,
            avg_doc_len=avg_doc_len,
            build_seconds=build_seconds,
            k1=k1,
            b=b,
        )

    def search_by_query_id(self, *, query_id: str, top_k: int = 5) -> SearchResult:
        query_record = self.query_lookup.get(str(query_id))
        if query_record is None:
            raise KeyError(f"未找到 query_id={query_id}")
        return self.search(
            query_id=str(query_record["query_id"]),
            query_text=str(query_record["text"]),
            top_k=top_k,
        )

    def search(
        self,
        *,
        query_id: str,
        query_text: str,
        top_k: int = 5,
    ) -> SearchResult:
        query_tokens = tokenize_text(query_text)
        token_counter = Counter(query_tokens)

        start = perf_counter()
        score_by_doc: dict[int, float] = {}
        for token, query_tf in token_counter.items():
            posting = self.postings.get(token)
            if posting is None:
                continue
            doc_ids, tf_values = posting
            idf = _bm25_idf(self.doc_count, len(doc_ids))
            for doc_row_id, tf in zip(doc_ids, tf_values):
                doc_len = self.doc_lengths[doc_row_id]
                score = _bm25_term_score(
                    tf=tf,
                    doc_len=doc_len,
                    avg_doc_len=self.avg_doc_len,
                    idf=idf,
                    k1=self.k1,
                    b=self.b,
                )
                score_by_doc[doc_row_id] = score_by_doc.get(doc_row_id, 0.0) + query_tf * score

        ranked_docs = sorted(
            score_by_doc.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]
        query_seconds = round(perf_counter() - start, 6)
        hits = self._build_hits(ranked_docs)

        return SearchResult(
            method="bm25",
            query_id=query_id,
            query_text=query_text,
            top_k=top_k,
            space="lexical",
            method_params={
                "k1": self.k1,
                "b": self.b,
                "tokenizer": TOKENIZER_NAME,
            },
            build_seconds=self.build_seconds,
            query_seconds=query_seconds,
            hit_count=len(hits),
            hits=hits,
        )

    def _build_hits(self, ranked_docs: list[tuple[int, float]]) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for rank, (doc_row_id, score) in enumerate(ranked_docs, start=1):
            record = self.doc_store[doc_row_id]
            hits.append(
                SearchHit(
                    rank=rank,
                    score=round(float(score), 6),
                    chunk_id=str(record["chunk_id"]),
                    doc_id=str(record["doc_id"]),
                    title=str(record["title"]),
                    source=str(record["source"]),
                    source_path=str(record["source_path"]),
                    paragraph_id=int(record["paragraph_id"]),
                    chunk_index=int(record["chunk_index"]),
                    text=str(record["text"]),
                )
            )
        return hits


def tokenize_text(text: str) -> list[str]:
    normalized = _normalize_text(text)
    if not normalized:
        return []

    tokens: list[str] = []
    ascii_buffer: list[str] = []
    chinese_buffer: list[str] = []

    def flush_ascii() -> None:
        if ascii_buffer:
            tokens.append("".join(ascii_buffer))
            ascii_buffer.clear()

    def flush_chinese() -> None:
        if not chinese_buffer:
            return
        chunk = "".join(chinese_buffer)
        if len(chunk) == 1:
            tokens.append(chunk)
        else:
            tokens.extend(chunk[index : index + 2] for index in range(len(chunk) - 1))
        chinese_buffer.clear()

    for char in normalized:
        if _is_ascii_alnum(char):
            flush_chinese()
            ascii_buffer.append(char)
            continue
        if _is_chinese_char(char):
            flush_ascii()
            chinese_buffer.append(char)
            continue
        flush_ascii()
        flush_chinese()

    flush_ascii()
    flush_chinese()
    return tokens


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _is_ascii_alnum(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _is_chinese_char(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _bm25_idf(doc_count: int, doc_freq: int) -> float:
    return math.log(1.0 + (doc_count - doc_freq + 0.5) / (doc_freq + 0.5))


def _bm25_term_score(
    *,
    tf: int,
    doc_len: int,
    avg_doc_len: float,
    idf: float,
    k1: float,
    b: float,
) -> float:
    if tf <= 0:
        return 0.0
    if avg_doc_len <= 0:
        avg_doc_len = 1.0
    length_norm = 1.0 - b + b * (doc_len / avg_doc_len)
    return idf * (tf * (k1 + 1.0)) / (tf + k1 * length_norm)


def _build_query_lookup(query_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(record["query_id"]): record
        for record in query_records
    }


def _resolve_store_files(store_dir: Path) -> dict[str, Path]:
    return {
        "manifest": store_dir / "bm25_manifest.json",
        "doc_store": store_dir / "bm25_doc_store.jsonl",
        "index": store_dir / "bm25_index.pkl",
    }


def _store_ready(store_files: dict[str, Path]) -> bool:
    return all(path.exists() for path in store_files.values())


def _manifest_matches(
    *,
    manifest: dict[str, Any],
    corpus_chunks_path: Path,
    queries_path: Path,
) -> bool:
    return (
        manifest.get("tokenizer_name") == TOKENIZER_NAME
        and manifest.get("corpus_chunks_path") == str(corpus_chunks_path)
        and manifest.get("queries_path") == str(queries_path)
    )


def _write_doc_store(path: Path, records: list[BM25DocRecord]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def _write_result_json(result: SearchResult, output_path: Path) -> None:
    output_path.write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
