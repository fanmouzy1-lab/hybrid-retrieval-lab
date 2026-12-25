from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@dataclass(slots=True)
class CorpusVectorRecord:
    vector_row_id: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    source_path: str
    paragraph_id: int
    chunk_index: int
    text: str
    char_count: int


@dataclass(slots=True)
class QueryVectorRecord:
    vector_row_id: int
    query_id: str
    text: str
    char_count: int


class BaseEmbedder:
    backend_name = "base"

    def encode_documents(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        raise NotImplementedError

    def encode_queries(
        self,
        texts: list[str],
        batch_size: int = 128,
        query_instruction: str | None = None,
    ) -> np.ndarray:
        raise NotImplementedError


class HashingEmbedder(BaseEmbedder):
    backend_name = "hashing"

    def __init__(self, dim: int = 256, ngram_range: tuple[int, int] = (2, 3)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range

    def encode_documents(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        del batch_size
        return self._encode_texts(texts)

    def encode_queries(
        self,
        texts: list[str],
        batch_size: int = 128,
        query_instruction: str | None = None,
    ) -> np.ndarray:
        del batch_size
        prefixed_texts = _apply_query_instruction(texts, query_instruction)
        return self._encode_texts(prefixed_texts)

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_id, text in enumerate(texts):
            matrix[row_id] = self._encode_single(text)
        return matrix

    def _encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        normalized = " ".join(text.strip().split())
        if not normalized:
            return vector

        tokens = self._char_ngrams(normalized)
        if not tokens:
            tokens = [normalized]

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector

    def _char_ngrams(self, text: str) -> list[str]:
        compact = text.replace(" ", "")
        grams: list[str] = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            if len(compact) < n:
                continue
            grams.extend(compact[i : i + n] for i in range(len(compact) - n + 1))
        return grams


class SentenceTransformerEmbedder(BaseEmbedder):
    backend_name = "sentence_transformer"

    def __init__(
        self,
        model_name: str,
        *,
        local_files_only: bool = False,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "当前环境未安装 sentence-transformers，无法使用正式中文 embedding 模型。"
            ) from exc

        self.model_name = model_name
        self.model = SentenceTransformer(
            model_name,
            local_files_only=local_files_only,
            device=device,
        )

    def encode_documents(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_queries(
        self,
        texts: list[str],
        batch_size: int = 128,
        query_instruction: str | None = None,
    ) -> np.ndarray:
        prefixed_texts = _apply_query_instruction(texts, query_instruction)
        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


def build_embedder(
    backend: str,
    *,
    model_name: str = "BAAI/bge-small-zh-v1.5",
    dim: int = 256,
    local_files_only: bool = False,
    device: str | None = None,
) -> BaseEmbedder:
    if backend == "hashing":
        return HashingEmbedder(dim=dim)
    if backend == "sentence_transformer":
        return SentenceTransformerEmbedder(
            model_name=model_name,
            local_files_only=local_files_only,
            device=device,
        )
    raise ValueError(f"不支持的向量后端: {backend}")


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as file:
        for line in file:
            raw = line.strip()
            if not raw:
                continue
            records.append(json.loads(raw))
    return records


def vectorize_dataset(
    *,
    chunks_path: str | Path,
    queries_path: str | Path,
    output_dir: str | Path,
    backend: str = "sentence_transformer",
    model_name: str = "BAAI/bge-small-zh-v1.5",
    query_instruction: str = BGE_ZH_QUERY_INSTRUCTION,
    batch_size: int = 128,
    dim: int = 256,
    local_files_only: bool = False,
    device: str | None = None,
    progress_interval: int = 50,
) -> dict[str, Any]:
    chunk_records = load_jsonl_records(chunks_path)
    query_records = load_jsonl_records(queries_path)
    embedder = build_embedder(
        backend=backend,
        model_name=model_name,
        dim=dim,
        local_files_only=local_files_only,
        device=device,
    )

    resolved_device = _resolve_device_name(embedder)
    resolved_model = model_name if backend == "sentence_transformer" else "hashing-char-ngram"
    print(f"[vectorize] backend={backend} model={resolved_model}")
    print(f"[vectorize] device={resolved_device} batch_size={batch_size}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    corpus_metadata = _build_corpus_metadata(chunk_records)
    query_metadata = _build_query_metadata(query_records)

    corpus_texts = [record["text"] for record in chunk_records]
    query_texts = [record["text"] for record in query_records]

    corpus_start = perf_counter()
    corpus_shape = _encode_to_npy(
        embedder=embedder,
        texts=corpus_texts,
        output_file=output_path / "corpus_embeddings.npy",
        batch_size=batch_size,
        encode_mode="documents",
        query_instruction=None,
        progress_interval=progress_interval,
    )
    corpus_seconds = round(perf_counter() - corpus_start, 3)

    query_start = perf_counter()
    query_shape = _encode_to_npy(
        embedder=embedder,
        texts=query_texts,
        output_file=output_path / "query_embeddings.npy",
        batch_size=batch_size,
        encode_mode="queries",
        query_instruction=query_instruction,
        progress_interval=progress_interval,
    )
    query_seconds = round(perf_counter() - query_start, 3)

    _write_jsonl(output_path / "corpus_metadata.jsonl", corpus_metadata)
    _write_jsonl(output_path / "query_metadata.jsonl", query_metadata)

    manifest = {
        "backend": backend,
        "model_name": resolved_model,
        "query_instruction": query_instruction or "",
        "batch_size": batch_size,
        "device": resolved_device,
        "local_files_only": local_files_only,
        "corpus_count": len(corpus_metadata),
        "query_count": len(query_metadata),
        "corpus_vector_dim": corpus_shape[1],
        "query_vector_dim": query_shape[1],
        "corpus_encode_seconds": corpus_seconds,
        "query_encode_seconds": query_seconds,
        "chunks_path": str(Path(chunks_path)),
        "queries_path": str(Path(queries_path)),
        "corpus_embedding_file": str(output_path / "corpus_embeddings.npy"),
        "query_embedding_file": str(output_path / "query_embeddings.npy"),
        "corpus_metadata_file": str(output_path / "corpus_metadata.jsonl"),
        "query_metadata_file": str(output_path / "query_metadata.jsonl"),
    }
    (output_path / "vector_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def _encode_to_npy(
    *,
    embedder: BaseEmbedder,
    texts: list[str],
    output_file: Path,
    batch_size: int,
    encode_mode: str,
    query_instruction: str | None,
    progress_interval: int,
) -> tuple[int, int]:
    if not texts:
        raise ValueError("待编码文本为空")

    total = len(texts)
    first_end = min(batch_size, total)
    first_batch = texts[:first_end]
    first_embeddings = _encode_batch(
        embedder=embedder,
        texts=first_batch,
        batch_size=batch_size,
        encode_mode=encode_mode,
        query_instruction=query_instruction,
    )
    vector_dim = int(first_embeddings.shape[1])

    matrix = np.lib.format.open_memmap(
        output_file,
        mode="w+",
        dtype=np.float32,
        shape=(total, vector_dim),
    )
    matrix[:first_end] = first_embeddings
    print(f"[{encode_mode}] {first_end}/{total}")

    batch_index = 1
    total_batches = (total + batch_size - 1) // batch_size
    for start in range(first_end, total, batch_size):
        end = min(start + batch_size, total)
        batch_embeddings = _encode_batch(
            embedder=embedder,
            texts=texts[start:end],
            batch_size=batch_size,
            encode_mode=encode_mode,
            query_instruction=query_instruction,
        )
        matrix[start:end] = batch_embeddings
        batch_index += 1
        if batch_index % progress_interval == 0 or end == total:
            print(f"[{encode_mode}] {end}/{total} batches={batch_index}/{total_batches}")

    matrix.flush()
    return total, vector_dim


def _encode_batch(
    *,
    embedder: BaseEmbedder,
    texts: list[str],
    batch_size: int,
    encode_mode: str,
    query_instruction: str | None,
) -> np.ndarray:
    if encode_mode == "documents":
        return embedder.encode_documents(texts, batch_size=batch_size)
    if encode_mode == "queries":
        return embedder.encode_queries(
            texts,
            batch_size=batch_size,
            query_instruction=query_instruction,
        )
    raise ValueError(f"不支持的编码模式: {encode_mode}")


def _build_corpus_metadata(chunk_records: list[dict[str, Any]]) -> list[CorpusVectorRecord]:
    metadata: list[CorpusVectorRecord] = []
    for row_id, record in enumerate(chunk_records):
        metadata.append(
            CorpusVectorRecord(
                vector_row_id=row_id,
                chunk_id=record["chunk_id"],
                doc_id=record["doc_id"],
                title=record["title"],
                source=record["source"],
                source_path=record["source_path"],
                paragraph_id=record["paragraph_id"],
                chunk_index=record["chunk_index"],
                text=record["text"],
                char_count=record["char_count"],
            )
        )
    return metadata


def _build_query_metadata(query_records: list[dict[str, Any]]) -> list[QueryVectorRecord]:
    metadata: list[QueryVectorRecord] = []
    for row_id, record in enumerate(query_records):
        text = str(record["text"])
        metadata.append(
            QueryVectorRecord(
                vector_row_id=row_id,
                query_id=str(record["query_id"]),
                text=text,
                char_count=len(text),
            )
        )
    return metadata


def _write_jsonl(path: Path, records: list[Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def _apply_query_instruction(
    texts: list[str],
    query_instruction: str | None,
) -> list[str]:
    if not query_instruction:
        return texts
    return [f"{query_instruction}{text}" for text in texts]


def _resolve_device_name(embedder: BaseEmbedder) -> str:
    if hasattr(embedder, "model") and hasattr(embedder.model, "device"):
        return str(embedder.model.device)
    return "cpu"
