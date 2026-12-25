from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

SUPPORTED_SUFFIXES = {".txt", ".md", ".jsonl"}


@dataclass(slots=True)
class RawDocument:
    doc_id: str
    title: str
    source: str
    source_path: str
    text: str


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    source_path: str
    paragraph_id: int
    chunk_index: int
    text: str
    char_count: int


def clean_text(text: str) -> str:
    text = (
        text.replace("\ufeff", "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u3000", " ")
    )
    lines = [_normalize_line(line) for line in text.split("\n")]

    paragraphs: list[str] = []
    buffer = ""
    for line in lines:
        if not line:
            if buffer:
                paragraphs.append(buffer)
                buffer = ""
            continue
        if not buffer:
            buffer = line
            continue
        if _needs_space(buffer, line):
            buffer += " " + line
        else:
            buffer += line

    if buffer:
        paragraphs.append(buffer)

    return "\n\n".join(paragraphs)


def split_paragraphs(text: str) -> list[str]:
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    if overlap_chars < 0:
        raise ValueError("overlap_chars 不能小于 0")
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars 必须小于 max_chars")

    sentences: list[str] = []
    for sentence in _split_sentences(text):
        if len(sentence) <= max_chars:
            sentences.append(sentence)
        else:
            sentences.extend(_hard_split(sentence, max_chars))

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if not current:
            current = sentence
            continue
        if len(current) + len(sentence) <= max_chars:
            current += sentence
            continue
        chunks.append(current)
        overlap = current[-overlap_chars:] if overlap_chars else ""
        current = overlap + sentence
        if len(current) > max_chars:
            overflow_parts = _hard_split(current, max_chars)
            chunks.extend(overflow_parts[:-1])
            current = overflow_parts[-1]

    if current:
        chunks.append(current)

    return [item.strip() for item in chunks if item.strip()]


def load_documents(input_dir: Path) -> list[RawDocument]:
    files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    documents: list[RawDocument] = []
    counter = 1
    for path in files:
        if path.suffix.lower() == ".jsonl":
            loaded = _load_jsonl_documents(path, input_dir, counter)
            documents.extend(loaded)
            counter += len(loaded)
            continue
        text = path.read_text(encoding="utf-8")
        documents.append(
            RawDocument(
                doc_id=f"doc_{counter:04d}",
                title=path.stem,
                source=_infer_source(path, input_dir),
                source_path=path.relative_to(input_dir).as_posix(),
                text=text,
            )
        )
        counter += 1
    return documents


def build_chunks(
    documents: list[RawDocument], max_chars: int, overlap_chars: int
) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    for document in documents:
        cleaned = clean_text(document.text)
        paragraphs = split_paragraphs(cleaned)
        chunk_index = 1
        for paragraph_id, paragraph in enumerate(paragraphs, start=1):
            for chunk in chunk_text(paragraph, max_chars=max_chars, overlap_chars=overlap_chars):
                records.append(
                    ChunkRecord(
                        chunk_id=f"{document.doc_id}_chunk_{chunk_index:04d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        source=document.source,
                        source_path=document.source_path,
                        paragraph_id=paragraph_id,
                        chunk_index=chunk_index,
                        text=chunk,
                        char_count=len(chunk),
                    )
                )
                chunk_index += 1
    return records


def write_jsonl(output_path: Path, records: list[ChunkRecord]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def write_stats(
    output_path: Path,
    documents: list[RawDocument],
    records: list[ChunkRecord],
    max_chars: int,
    overlap_chars: int,
) -> dict:
    source_counter = Counter(doc.source for doc in documents)
    avg_chunk_chars = round(
        sum(record.char_count for record in records) / len(records), 2
    ) if records else 0
    stats = {
        "document_count": len(documents),
        "chunk_count": len(records),
        "avg_chunk_chars": avg_chunk_chars,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
        "sources": dict(sorted(source_counter.items())),
    }
    output_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def preprocess_corpus(
    input_dir: str | Path,
    output_dir: str | Path,
    max_chars: int = 220,
    overlap_chars: int = 40,
) -> dict:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    documents = load_documents(input_path)
    records = build_chunks(documents, max_chars=max_chars, overlap_chars=overlap_chars)
    write_jsonl(output_path / "corpus_chunks.jsonl", records)
    return write_stats(
        output_path / "corpus_stats.json",
        documents,
        records,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def _normalize_line(line: str) -> str:
    line = re.sub(r"^#+\s*", "", line.strip())
    line = re.sub(r"[ \t]+", " ", line)
    return line


def _needs_space(left: str, right: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]$", left) and re.match(r"^[A-Za-z0-9]", right))


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[。！？；!?;])", text)
    return [part.strip() for part in parts if part and part.strip()]


def _hard_split(text: str, max_chars: int) -> list[str]:
    return [text[i : i + max_chars].strip() for i in range(0, len(text), max_chars)]


def _infer_source(path: Path, input_dir: Path) -> str:
    relative = path.relative_to(input_dir)
    if len(relative.parts) >= 2:
        return relative.parts[0]
    return "default"


def _load_jsonl_documents(
    path: Path, input_dir: Path, start_index: int
) -> list[RawDocument]:
    documents: list[RawDocument] = []
    with path.open("r", encoding="utf-8") as file:
        for offset, line in enumerate(file, start=0):
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            documents.append(
                RawDocument(
                    doc_id=f"doc_{start_index + len(documents):04d}",
                    title=str(item.get("title") or f"{path.stem}_{offset + 1}"),
                    source=str(item.get("source") or _infer_source(path, input_dir)),
                    source_path=path.relative_to(input_dir).as_posix(),
                    text=text,
                )
            )
    return documents
