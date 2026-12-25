from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any

from huggingface_hub import snapshot_download
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .bm25_search import BM25Retriever
from .embedding import BGE_ZH_QUERY_INSTRUCTION, build_embedder
from .hnsw_search import (
    HNSWRetriever,
    SearchHit as HNSWSearchHit,
    SearchResult as HNSWSearchResult,
    _distance_to_score,
)
from .hybrid_search import HybridRetriever, SearchResult as HybridSearchResult


DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(slots=True)
class RAGGenerationResult:
    model_name: str
    device: str
    prompt_chars: int
    generation_seconds: float
    answer: str
    references: list[dict[str, Any]]


class LocalLLM:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_LLM_MODEL,
        device: str | None = None,
        local_files_only: bool = True,
    ) -> None:
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.device = resolved_device
        self.local_files_only = local_files_only

        model_path = _resolve_model_path(
            model_name=model_name,
            local_files_only=local_files_only,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            local_files_only=True,
        )
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        *,
        question: str,
        hits: list[Any],
        max_context_chunks: int = 3,
        max_chars_per_chunk: int = 220,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> RAGGenerationResult:
        references = _build_references(
            hits,
            max_context_chunks=max_context_chunks,
            max_chars_per_chunk=max_chars_per_chunk,
        )
        prompt = _build_rag_prompt(question=question, references=references)
        model_inputs = _tokenize_chat_prompt(
            tokenizer=self.tokenizer,
            prompt=prompt,
            device=self.device,
        )

        generation_start = perf_counter()
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                **generation_kwargs,
            )
        generation_seconds = round(perf_counter() - generation_start, 6)

        new_tokens = generated_ids[:, model_inputs.input_ids.shape[1] :]
        answer = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        answer = _sanitize_generated_answer(
            answer=answer,
            references=references,
        )
        return RAGGenerationResult(
            model_name=self.model_name,
            device=self.device,
            prompt_chars=len(prompt),
            generation_seconds=generation_seconds,
            answer=answer,
            references=references,
        )


class LocalRAGPipeline:
    def __init__(
        self,
        *,
        processed_data_dir: str | Path,
        vector_store_dir: str | Path,
        bm25_store_dir: str | Path | None = None,
        llm_model_name: str = DEFAULT_LLM_MODEL,
        llm_device: str | None = None,
        llm_local_files_only: bool = True,
        embedding_device: str | None = None,
    ) -> None:
        self.processed_data_dir = Path(processed_data_dir)
        self.vector_store_dir = Path(vector_store_dir)
        self.bm25_store_dir = Path(bm25_store_dir) if bm25_store_dir is not None else self.processed_data_dir / "bm25_store"
        self.llm_model_name = llm_model_name
        self.llm_device = llm_device
        self.llm_local_files_only = llm_local_files_only
        self.embedding_device = embedding_device

        manifest_path = self.vector_store_dir / "vector_manifest.json"
        self.vector_manifest = _load_json_if_exists(manifest_path)
        self.embedding_backend = str(self.vector_manifest.get("backend", "sentence_transformer"))
        self.embedding_model_name = str(self.vector_manifest.get("model_name", "BAAI/bge-small-zh-v1.5"))
        self.query_instruction = str(
            self.vector_manifest.get("query_instruction", BGE_ZH_QUERY_INSTRUCTION)
        )
        self.embedding_local_files_only = bool(self.vector_manifest.get("local_files_only", True))

        self.bm25_retriever: BM25Retriever | None = None
        self.hnsw_retriever: HNSWRetriever | None = None
        self.hybrid_retriever: HybridRetriever | None = None
        self.embedder = None
        self.llm: LocalLLM | None = None

    def answer_question(
        self,
        *,
        method: str,
        top_k: int,
        query_id: str | None = None,
        question: str | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        bm25_top_k: int = 20,
        hnsw_top_k: int = 20,
        rrf_k: int = 20,
        bm25_weight: float = 1.0,
        hnsw_weight: float = 2.0,
        hnsw_anchor_k: int = 4,
        hnsw_M: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 200,
        max_context_chunks: int = 3,
        max_chars_per_chunk: int = 220,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> dict[str, Any]:
        retrieval_result = self.retrieve(
            method=method,
            top_k=top_k,
            query_id=query_id,
            question=question,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            bm25_top_k=bm25_top_k,
            hnsw_top_k=hnsw_top_k,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            hnsw_weight=hnsw_weight,
            hnsw_anchor_k=hnsw_anchor_k,
            hnsw_M=hnsw_M,
            hnsw_ef_construction=hnsw_ef_construction,
            hnsw_ef_search=hnsw_ef_search,
        )
        llm = self._ensure_llm()
        generation_result = llm.generate(
            question=str(retrieval_result.query_text),
            hits=list(retrieval_result.hits),
            max_context_chunks=max_context_chunks,
            max_chars_per_chunk=max_chars_per_chunk,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        return {
            "question": str(retrieval_result.query_text),
            "method": method,
            "retrieval": asdict(retrieval_result),
            "generation": asdict(generation_result),
        }

    def retrieve(
        self,
        *,
        method: str,
        top_k: int,
        query_id: str | None = None,
        question: str | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        bm25_top_k: int = 20,
        hnsw_top_k: int = 20,
        rrf_k: int = 20,
        bm25_weight: float = 1.0,
        hnsw_weight: float = 2.0,
        hnsw_anchor_k: int = 4,
        hnsw_M: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 200,
    ) -> Any:
        resolved_question = _resolve_question_input(query_id=query_id, question=question)

        if method == "bm25":
            retriever = self._ensure_bm25_retriever(k1=bm25_k1, b=bm25_b)
            if query_id is not None:
                return retriever.search_by_query_id(query_id=query_id, top_k=top_k)
            return retriever.search(
                query_id="adhoc",
                query_text=resolved_question,
                top_k=top_k,
            )

        if method == "hnsw":
            retriever = self._ensure_hnsw_retriever(
                M=hnsw_M,
                ef_construction=hnsw_ef_construction,
            )
            if query_id is not None:
                return retriever.search_by_query_id(
                    query_id=query_id,
                    top_k=top_k,
                    ef_search=hnsw_ef_search,
                )
            return self._search_hnsw_by_text(
                question=resolved_question,
                top_k=top_k,
                ef_search=hnsw_ef_search,
            )

        if method == "hybrid":
            retriever = self._ensure_hybrid_retriever(
                bm25_k1=bm25_k1,
                bm25_b=bm25_b,
                hnsw_M=hnsw_M,
                hnsw_ef_construction=hnsw_ef_construction,
            )
            if query_id is not None:
                return retriever.search_by_query_id(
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
            return self._search_hybrid_by_text(
                question=resolved_question,
                top_k=top_k,
                bm25_top_k=bm25_top_k,
                hnsw_top_k=hnsw_top_k,
                rrf_k=rrf_k,
                bm25_weight=bm25_weight,
                hnsw_weight=hnsw_weight,
                hnsw_anchor_k=hnsw_anchor_k,
                ef_search=hnsw_ef_search,
            )

        raise ValueError(f"不支持的 method: {method}")

    def _ensure_bm25_retriever(self, *, k1: float, b: float) -> BM25Retriever:
        if self.bm25_retriever is not None:
            return self.bm25_retriever
        self.bm25_retriever = BM25Retriever.load_or_build(
            corpus_chunks_path=self.processed_data_dir / "corpus_chunks.jsonl",
            queries_path=self.processed_data_dir / "queries.jsonl",
            bm25_store_dir=self.bm25_store_dir,
            k1=k1,
            b=b,
            force_rebuild=False,
        )
        return self.bm25_retriever

    def _ensure_hnsw_retriever(
        self,
        *,
        M: int,
        ef_construction: int,
    ) -> HNSWRetriever:
        if (
            self.hnsw_retriever is not None
            and self.hnsw_retriever.index is not None
            and self.hnsw_retriever.M == M
            and self.hnsw_retriever.ef_construction == ef_construction
        ):
            return self.hnsw_retriever

        retriever = HNSWRetriever.load(
            corpus_embeddings_path=self.vector_store_dir / "corpus_embeddings.npy",
            corpus_metadata_path=self.vector_store_dir / "corpus_metadata.jsonl",
            query_embeddings_path=self.vector_store_dir / "query_embeddings.npy",
            query_metadata_path=self.vector_store_dir / "query_metadata.jsonl",
            space="cosine",
        )
        retriever.build(M=M, ef_construction=ef_construction)
        self.hnsw_retriever = retriever
        return retriever

    def _ensure_hybrid_retriever(
        self,
        *,
        bm25_k1: float,
        bm25_b: float,
        hnsw_M: int,
        hnsw_ef_construction: int,
    ) -> HybridRetriever:
        if self.hybrid_retriever is not None:
            if (
                self.hybrid_retriever.hnsw_retriever.index is not None
                and self.hybrid_retriever.hnsw_retriever.M == hnsw_M
                and self.hybrid_retriever.hnsw_retriever.ef_construction == hnsw_ef_construction
            ):
                return self.hybrid_retriever

        bm25_retriever = self._ensure_bm25_retriever(k1=bm25_k1, b=bm25_b)
        hnsw_retriever = self._ensure_hnsw_retriever(
            M=hnsw_M,
            ef_construction=hnsw_ef_construction,
        )
        hybrid_retriever = HybridRetriever(
            bm25_retriever=bm25_retriever,
            hnsw_retriever=hnsw_retriever,
        )
        hybrid_retriever.build_seconds = round(
            bm25_retriever.build_seconds + hnsw_retriever.build_seconds,
            6,
        )
        self.hybrid_retriever = hybrid_retriever
        return hybrid_retriever

    def _ensure_embedder(self):
        if self.embedder is not None:
            return self.embedder
        self.embedder = build_embedder(
            self.embedding_backend,
            model_name=self.embedding_model_name,
            dim=int(self.vector_manifest.get("corpus_vector_dim", 256)),
            local_files_only=self.embedding_local_files_only,
            device=self.embedding_device,
        )
        return self.embedder

    def _ensure_llm(self) -> LocalLLM:
        if self.llm is not None:
            return self.llm
        self.llm = LocalLLM(
            model_name=self.llm_model_name,
            device=self.llm_device,
            local_files_only=self.llm_local_files_only,
        )
        return self.llm

    def _search_hnsw_by_text(
        self,
        *,
        question: str,
        top_k: int,
        ef_search: int,
    ) -> HNSWSearchResult:
        retriever = self.hnsw_retriever
        if retriever is None or retriever.index is None:
            raise RuntimeError("HNSW 索引尚未构建")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        embedder = self._ensure_embedder()
        query_vector = embedder.encode_queries(
            [question],
            batch_size=1,
            query_instruction=self.query_instruction,
        )[0]

        candidate_count = min(top_k, retriever.index.get_current_count())
        if candidate_count == 0:
            raise ValueError("The HNSW index is empty")
        retriever.index.set_ef(max(ef_search, candidate_count))
        start = perf_counter()
        labels, distances = retriever.index.knn_query(query_vector, k=candidate_count)
        query_seconds = round(perf_counter() - start, 6)
        hits = _build_hnsw_hits(
            retriever=retriever,
            labels=labels[0],
            distances=distances[0],
        )

        return HNSWSearchResult(
            method="hnsw",
            query_id="adhoc",
            query_text=question,
            top_k=top_k,
            space=retriever.space,
            method_params={
                "M": retriever.M,
                "ef_construction": retriever.ef_construction,
                "ef_search": ef_search,
            },
            build_seconds=retriever.build_seconds,
            query_seconds=query_seconds,
            hit_count=len(hits),
            hits=hits,
        )

    def _search_hybrid_by_text(
        self,
        *,
        question: str,
        top_k: int,
        bm25_top_k: int,
        hnsw_top_k: int,
        rrf_k: int,
        bm25_weight: float,
        hnsw_weight: float,
        hnsw_anchor_k: int,
        ef_search: int,
    ) -> HybridSearchResult:
        if self.hybrid_retriever is None:
            raise RuntimeError("Hybrid 检索器尚未初始化")
        bm25_retriever = self.hybrid_retriever.bm25_retriever
        hnsw_result = self._search_hnsw_by_text(
            question=question,
            top_k=hnsw_top_k,
            ef_search=ef_search,
        )
        bm25_result = bm25_retriever.search(
            query_id="adhoc",
            query_text=question,
            top_k=bm25_top_k,
        )
        start = perf_counter()
        hits = self.hybrid_retriever._fuse_hits(
            bm25_hits=bm25_result.hits,
            hnsw_hits=hnsw_result.hits,
            top_k=top_k,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            hnsw_weight=hnsw_weight,
            hnsw_anchor_k=hnsw_anchor_k,
        )
        fusion_seconds = perf_counter() - start
        query_seconds = round(
            float(bm25_result.query_seconds) + float(hnsw_result.query_seconds) + fusion_seconds,
            6,
        )

        return HybridSearchResult(
            method="hybrid",
            query_id="adhoc",
            query_text=question,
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
                "bm25_k1": bm25_retriever.k1,
                "bm25_b": bm25_retriever.b,
                "hnsw_M": self.hybrid_retriever.hnsw_retriever.M,
                "hnsw_ef_construction": self.hybrid_retriever.hnsw_retriever.ef_construction,
                "hnsw_ef_search": ef_search,
                "hnsw_space": self.hybrid_retriever.hnsw_retriever.space,
                "bm25_query_seconds": bm25_result.query_seconds,
                "hnsw_query_seconds": hnsw_result.query_seconds,
            },
            build_seconds=self.hybrid_retriever.build_seconds,
            query_seconds=query_seconds,
            hit_count=len(hits),
            hits=hits,
        )


def _build_hnsw_hits(
    *,
    retriever: HNSWRetriever,
    labels: Any,
    distances: Any,
) -> list[HNSWSearchHit]:
    hits: list[HNSWSearchHit] = []
    for rank, (label, distance) in enumerate(zip(labels, distances), start=1):
        metadata = retriever.corpus_metadata[int(label)]
        hits.append(
            HNSWSearchHit(
                rank=rank,
                score=round(_distance_to_score(float(distance), retriever.space), 6),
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


def _build_references(
    hits: list[Any],
    *,
    max_context_chunks: int,
    max_chars_per_chunk: int,
) -> list[dict[str, Any]]:
    references: list[dict[str, Any]] = []
    for hit in hits[:max_context_chunks]:
        text = " ".join(str(hit.text).split())
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + "..."
        references.append(
            {
                "rank": int(hit.rank),
                "doc_id": str(hit.doc_id),
                "chunk_id": str(hit.chunk_id),
                "title": str(hit.title),
                "score": round(float(hit.score), 6),
                "text": text,
            }
        )
    return references


def _build_rag_prompt(*, question: str, references: list[dict[str, Any]]) -> str:
    evidence_blocks: list[str] = []
    for index, item in enumerate(references, start=1):
        evidence_blocks.append(
            "\n".join(
                [
                    f"[{index}] title={item['title']}; doc_id={item['doc_id']}; chunk_id={item['chunk_id']}; score={item['score']}",
                    item["text"],
                ]
            )
        )

    evidence_text = "\n\n".join(evidence_blocks) if evidence_blocks else "无参考片段"
    return (
        "你是一个检索增强问答助手。"
        "你必须只根据给定参考片段回答。"
        "严禁补充片段外的医学常识、常规建议、医生建议或推测。"
        "如果参考片段不足以支持结论，就明确说“根据给定资料无法确定”。"
        "回答时优先压缩和重组片段中的原有信息，不要扩写。\n\n"
        f"问题：{question}\n\n"
        f"参考片段：\n{evidence_text}\n\n"
        "现在直接输出最终结果，不要复述规则，不要复述题目。\n"
        "输出要求：\n"
        "1. 第一行必须以“答案：”开头，后面直接写正式答案。\n"
        "2. 第二行必须以“引用：”开头，后面直接写引用编号，例如 [1][2]。"
    )


def _tokenize_chat_prompt(*, tokenizer: Any, prompt: str, device: str) -> Any:
    messages = [
        {"role": "system", "content": "你是一个严谨的中文问答助手。"},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer([text], return_tensors="pt").to(device)


def _resolve_question_input(*, query_id: str | None, question: str | None) -> str:
    if query_id is not None and question is not None:
        raise ValueError("query_id 和 question 只能二选一")
    if query_id is None and (question is None or not question.strip()):
        raise ValueError("必须提供 query_id 或 question")
    return "" if question is None else question.strip()


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_model_path(*, model_name: str, local_files_only: bool) -> str:
    if Path(model_name).exists():
        return str(Path(model_name))
    return snapshot_download(
        repo_id=model_name,
        local_files_only=local_files_only,
    )


def _sanitize_generated_answer(*, answer: str, references: list[dict[str, Any]]) -> str:
    cleaned = answer.strip()
    cleaned = cleaned.replace("```", "").strip()

    # Small local models sometimes copy the format instructions instead of answering.
    bad_phrases = (
        "用2到4句话概括回答",
        "只写片段中明确出现的信息",
        "这种格式",
        "第一行必须以“答案：”开头",
        "第二行必须以“引用：”开头",
        "后面直接写正式答案",
        "后面直接写引用编号",
    )
    if any(phrase in cleaned for phrase in bad_phrases):
        cleaned = _drop_instruction_lines(cleaned)

    answer_line = ""
    quote_line = ""
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("答案：") and not answer_line:
            answer_line = line
            continue
        if line.startswith("引用：") and not quote_line:
            quote_line = line
            continue
        if not answer_line:
            answer_line = f"答案：{line}"

    if answer_line and _is_instruction_echo(answer_line):
        answer_line = ""
    if quote_line and _is_instruction_echo(quote_line):
        quote_line = ""

    if not answer_line:
        answer_line = "答案：当前本地小模型没有稳定生成总结，请以下方检索证据原文为准。"

    if not quote_line:
        max_ref = min(2, len(references))
        ref_text = "".join(f"[{index}]" for index in range(1, max_ref + 1))
        quote_line = f"引用：{ref_text}" if ref_text else "引用："

    return f"{answer_line}\n{quote_line}".strip()


def _drop_instruction_lines(text: str) -> str:
    kept_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_instruction_echo(line):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def _is_instruction_echo(line: str) -> bool:
    patterns = (
        r"^答案：?用\d+到\d+句话概括回答",
        r"^答案：?只写片段中明确出现的信息",
        r"^引用：?\[\d+\]\s*\[\d+\]",
        r"^引用：?.*这种格式",
        r"^第[一二]行必须以",
        r"^后面直接写正式答案",
        r"^后面直接写引用编号",
        r"^输出要求",
    )
    return any(re.search(pattern, line) for pattern in patterns)
