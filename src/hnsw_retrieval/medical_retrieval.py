from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from typing import Any

from .preprocess import RawDocument, build_chunks, write_jsonl

DATASET_REPO_ID = "mteb/MedicalRetrieval"
DATASET_REVISION = "bc05e883de33f26fb745fe57092796ceb65a48bb"
DATASET_FILES = {
    "corpus": "corpus/dev-00000-of-00001.parquet",
    "queries": "queries/dev-00000-of-00001.parquet",
    "qrels": "data/dev-00000-of-00001.parquet",
}
DATASET_SOURCE = "mteb/MedicalRetrieval"


@dataclass(slots=True)
class QueryRecord:
    query_id: str
    text: str


@dataclass(slots=True)
class QrelRecord:
    query_id: str
    doc_id: str
    score: int


def download_medical_retrieval(
    raw_dir: str | Path,
    *,
    force_download: bool = False,
    local_files_only: bool = False,
) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download

    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    resolved_paths: dict[str, Path] = {}
    for key, remote_file in DATASET_FILES.items():
        target_path = raw_path / f"{key}.parquet"
        if target_path.exists() and not force_download:
            resolved_paths[key] = target_path
            continue

        cached_path = hf_hub_download(
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            revision=DATASET_REVISION,
            filename=remote_file,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        shutil.copy2(cached_path, target_path)
        resolved_paths[key] = target_path
    return resolved_paths


def prepare_medical_retrieval(
    raw_dir: str | Path,
    output_dir: str | Path,
    *,
    max_chars: int = 220,
    overlap_chars: int = 40,
    download: bool = True,
    local_files_only: bool = False,
    force_download: bool = False,
) -> dict[str, Any]:
    raw_path = Path(raw_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if download:
        dataset_paths = download_medical_retrieval(
            raw_path,
            force_download=force_download,
            local_files_only=local_files_only,
        )
    else:
        dataset_paths = {
            key: raw_path / f"{key}.parquet"
            for key in DATASET_FILES
        }

    _ensure_files_exist(dataset_paths)

    documents, corpus_summary = load_medical_corpus(dataset_paths["corpus"])
    chunk_records = build_chunks(
        documents,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    queries = load_queries(dataset_paths["queries"])
    qrels = load_qrels(dataset_paths["qrels"])

    write_jsonl(output_path / "corpus_chunks.jsonl", chunk_records)
    _write_jsonl(output_path / "queries.jsonl", queries)
    _write_jsonl(output_path / "qrels.jsonl", qrels)

    stats = {
        "dataset": DATASET_SOURCE,
        "revision": DATASET_REVISION,
        "document_count": len(documents),
        "chunk_count": len(chunk_records),
        "query_count": len(queries),
        "qrel_count": len(qrels),
        "avg_document_chars": corpus_summary["avg_document_chars"],
        "avg_chunk_chars": _average([record.char_count for record in chunk_records]),
        "empty_title_count": corpus_summary["empty_title_count"],
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
        "sources": dict(sorted(Counter(doc.source for doc in documents).items())),
        "raw_files": {key: str(path) for key, path in dataset_paths.items()},
        "outputs": {
            "corpus_chunks": str(output_path / "corpus_chunks.jsonl"),
            "queries": str(output_path / "queries.jsonl"),
            "qrels": str(output_path / "qrels.jsonl"),
        },
    }
    (output_path / "preprocess_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def load_medical_corpus(corpus_path: str | Path) -> tuple[list[RawDocument], dict[str, Any]]:
    documents: list[RawDocument] = []
    char_counts: list[int] = []
    empty_title_count = 0
    for row in _iter_parquet_rows(corpus_path):
        doc_id = str(row["_id"])
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        raw_title = str(row.get("title") or "").strip()
        if not raw_title:
            empty_title_count += 1
        documents.append(
            RawDocument(
                doc_id=doc_id,
                title=raw_title or f"MedicalRetrieval_{doc_id}",
                source=DATASET_SOURCE,
                source_path="corpus.parquet",
                text=text,
            )
        )
        char_counts.append(len(text))

    return documents, {
        "avg_document_chars": _average(char_counts),
        "empty_title_count": empty_title_count,
    }


def load_queries(queries_path: str | Path) -> list[QueryRecord]:
    records: list[QueryRecord] = []
    for row in _iter_parquet_rows(queries_path):
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        records.append(
            QueryRecord(
                query_id=str(row["_id"]),
                text=text,
            )
        )
    return records


def load_qrels(qrels_path: str | Path) -> list[QrelRecord]:
    records: list[QrelRecord] = []
    for row in _iter_parquet_rows(qrels_path):
        records.append(
            QrelRecord(
                query_id=str(row["query-id"]),
                doc_id=str(row["corpus-id"]),
                score=int(row["score"]),
            )
        )
    return records


def _iter_parquet_rows(path: str | Path):
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            yield row


def _write_jsonl(path: Path, records: list[Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def _average(values: list[int]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 2)


def _ensure_files_exist(paths: dict[str, Path]) -> None:
    missing = [key for key, path in paths.items() if not path.exists()]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(f"缺少数据文件: {missing_text}")
