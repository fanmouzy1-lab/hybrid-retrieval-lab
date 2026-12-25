from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.embedding import load_jsonl_records
from hnsw_retrieval.local_rag import DEFAULT_LLM_MODEL, LocalRAGPipeline


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Local RAG Web</title>
  <style>
    :root {
      --bg: #f5ecd8;
      --paper: rgba(255, 251, 245, 0.9);
      --ink: #1f2c24;
      --muted: #5f685f;
      --line: rgba(31, 44, 36, 0.12);
      --accent: #b95834;
      --secondary: #2f6a52;
      --shadow: 0 24px 60px rgba(68, 48, 18, 0.16);
      --serif: "Noto Serif SC", "Source Han Serif SC", "Songti SC", Georgia, serif;
      --sans: "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
      --mono: "Cascadia Code", Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      font-family: var(--sans);
      background:
        radial-gradient(circle at top left, rgba(185, 88, 52, 0.22), transparent 28%),
        radial-gradient(circle at top right, rgba(47, 106, 82, 0.18), transparent 26%),
        linear-gradient(180deg, #f7efdf 0%, #efe1c6 100%);
    }
    .page {
      width: min(1240px, calc(100vw - 28px));
      margin: 20px auto;
      display: grid;
      gap: 18px;
    }
    .hero, .panel, .result {
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 24px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(12px);
    }
    .hero { display: none; }
    .eyebrow {
      display: inline-flex;
      width: fit-content;
      padding: 7px 12px;
      border-radius: 999px;
      background: rgba(31, 44, 36, 0.06);
      color: var(--muted);
      font-size: 13px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    .hero h1 {
      margin: 0;
      font-family: var(--serif);
      font-size: clamp(34px, 5vw, 56px);
      line-height: 1.02;
      letter-spacing: -0.03em;
    }
    .hero p { margin: 0; color: var(--muted); line-height: 1.75; }
    .stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    .stat {
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.64);
      border: 1px solid rgba(31, 44, 36, 0.08);
    }
    .stat-label { color: var(--muted); font-size: 13px; margin-bottom: 8px; }
    .stat-value { font-family: var(--serif); font-size: 26px; line-height: 1.1; }
    .notes { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
    .note {
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.58);
      border: 1px solid rgba(31, 44, 36, 0.08);
      color: var(--muted);
      line-height: 1.65;
      font-size: 14px;
    }
    .workspace {
      display: grid;
      grid-template-columns: minmax(340px, 420px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }
    .panel { padding: 22px; display: grid; gap: 16px; position: sticky; top: 14px; }
    .result { padding: 22px; display: grid; gap: 16px; min-height: 720px; }
    .section-title {
      margin: 0;
      font-family: var(--serif);
      font-size: 28px;
      line-height: 1.1;
    }
    .section-desc { margin: 0; color: var(--muted); line-height: 1.7; font-size: 14px; }
    .field { display: grid; gap: 8px; }
    .field-label {
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    textarea, select, input[type="number"] {
      width: 100%;
      border-radius: 14px;
      border: 1px solid rgba(31, 44, 36, 0.14);
      background: rgba(255, 255, 255, 0.84);
      color: var(--ink);
      font: inherit;
      outline: none;
    }
    textarea {
      min-height: 150px;
      resize: vertical;
      padding: 14px;
      line-height: 1.75;
    }
    select, input[type="number"] { height: 46px; padding: 0 12px; }
    textarea:focus, select:focus, input[type="number"]:focus {
      border-color: rgba(185, 88, 52, 0.34);
      box-shadow: 0 0 0 4px rgba(185, 88, 52, 0.1);
    }
    .grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
    .toggle {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.68);
      border: 1px solid rgba(31, 44, 36, 0.08);
    }
    .toggle strong { display: block; font-size: 15px; margin-bottom: 4px; }
    .toggle span { color: var(--muted); font-size: 13px; line-height: 1.5; }
    .switch { position: relative; width: 56px; height: 32px; flex: 0 0 auto; }
    .switch input { opacity: 0; width: 0; height: 0; }
    .slider {
      position: absolute;
      inset: 0;
      border-radius: 999px;
      background: rgba(31, 44, 36, 0.18);
      cursor: pointer;
      transition: background 160ms ease;
    }
    .slider::before {
      content: "";
      position: absolute;
      width: 24px;
      height: 24px;
      left: 4px;
      top: 4px;
      border-radius: 999px;
      background: white;
      box-shadow: 0 6px 18px rgba(31, 44, 36, 0.16);
      transition: transform 160ms ease;
    }
    .switch input:checked + .slider { background: var(--secondary); }
    .switch input:checked + .slider::before { transform: translateX(24px); }
    .chips { display: flex; flex-wrap: wrap; gap: 10px; }
    .chip {
      border: 1px solid rgba(31, 44, 36, 0.12);
      background: rgba(255, 255, 255, 0.72);
      border-radius: 999px;
      padding: 10px 14px;
      cursor: pointer;
      font: inherit;
    }
    .run-row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    .run-btn {
      border: 0;
      border-radius: 999px;
      padding: 14px 22px;
      background: linear-gradient(135deg, var(--accent), #964221);
      color: white;
      cursor: pointer;
      font: inherit;
      font-weight: 700;
      box-shadow: 0 14px 28px rgba(185, 88, 52, 0.22);
    }
    .run-btn:disabled { opacity: 0.72; cursor: wait; }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      min-height: 46px;
      padding: 0 14px;
      border-radius: 999px;
      background: rgba(47, 106, 82, 0.1);
      color: var(--secondary);
      font-size: 14px;
    }
    .status.error { background: rgba(185, 88, 52, 0.12); color: var(--accent); }
    .dot { width: 8px; height: 8px; border-radius: 999px; background: currentColor; }
    .badges, .summary {
      display: grid;
      gap: 12px;
    }
    .badges { grid-template-columns: repeat(auto-fit, minmax(150px, max-content)); }
    .badge {
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(31, 44, 36, 0.06);
      color: var(--muted);
      border: 1px solid rgba(31, 44, 36, 0.08);
      font-size: 13px;
    }
    .summary { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .card {
      padding: 18px;
      border-radius: 20px;
      background: white;
      border: 1px solid rgba(31, 44, 36, 0.08);
      box-shadow: 0 14px 32px rgba(68, 48, 18, 0.08);
    }
    .answer {
      display: grid;
      gap: 10px;
      background: linear-gradient(180deg, rgba(47, 106, 82, 0.08), white 34%);
    }
    .small {
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }
    .text {
      margin: 0;
      line-height: 1.85;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .evidence-list { display: grid; gap: 14px; }
    .ev-top {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: flex-start;
      margin-bottom: 10px;
    }
    .rank {
      min-width: 40px;
      height: 40px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 999px;
      background: rgba(47, 106, 82, 0.12);
      color: var(--secondary);
      font-family: var(--mono);
      font-weight: 700;
    }
    .ev-meta { flex: 1 1 auto; display: grid; gap: 5px; }
    .ev-title {
      margin: 0;
      font-family: var(--serif);
      font-size: 20px;
      line-height: 1.25;
    }
    .ev-sub {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
      word-break: break-all;
    }
    .score {
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(185, 88, 52, 0.1);
      color: var(--accent);
      font-family: var(--mono);
      font-size: 12px;
    }
    .empty {
      min-height: 240px;
      display: grid;
      place-items: center;
      text-align: center;
      color: var(--muted);
      line-height: 1.8;
    }
    @media (max-width: 1080px) {
      .workspace { grid-template-columns: 1fr; }
      .panel { position: static; }
      .stats, .notes, .summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 720px) {
      .page { width: min(100vw, calc(100vw - 16px)); margin: 10px auto 16px; }
      .hero, .panel, .result { padding: 16px; border-radius: 20px; }
      .stats, .notes, .summary, .grid2 { grid-template-columns: 1fr; }
      .hero h1 { font-size: 34px; }
    }
  </style>
</head>
<body>
  <main class="page">
    <section class="workspace">
      <aside class="panel">
        <div class="field">
          <div class="field-label">问题</div>
          <textarea id="questionInput" placeholder="输入问题"></textarea>
        </div>

        <div class="grid2">
          <div class="field">
            <div class="field-label">检索方法</div>
            <select id="methodSelect"></select>
          </div>
          <div class="field">
            <div class="field-label">Top-K</div>
            <select id="topKSelect"></select>
          </div>
        </div>

        <div class="grid2">
          <div class="field">
            <div class="field-label">生成长度</div>
            <input id="maxTokensInput" type="number" min="32" max="512" step="32" value="192" />
          </div>
          <div class="field">
            <div class="field-label">模式</div>
            <div class="toggle">
              <div>
                <strong id="modeTitle">RAG 回答</strong>
              </div>
              <label class="switch">
                <input id="retrieveOnlyInput" type="checkbox" />
                <span class="slider"></span>
              </label>
            </div>
          </div>
        </div>

        <div class="grid2">
          <div class="field">
            <div class="field-label">Temperature</div>
            <input id="temperatureInput" type="number" min="0" max="2" step="0.1" value="0.0" />
          </div>
          <div class="field">
            <div class="field-label">Top-P</div>
            <input id="topPInput" type="number" min="0.1" max="1" step="0.05" value="0.9" />
          </div>
        </div>

        <div class="run-row">
          <button id="runButton" class="run-btn" type="button">运行本地 RAG</button>
          <div id="status" class="status"><span class="dot"></span><span id="statusText">等待输入</span></div>
        </div>
      </aside>

      <section class="result">
        <div id="badges" class="badges"></div>
        <div id="summary" class="summary"></div>
        <div id="answer"></div>
        <div id="evidence"></div>
      </section>
    </section>
  </main>

  <script>
    function escapeHtml(v) {
      return String(v ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
    }
    function formatNumber(v) {
      if (typeof v !== "number") return String(v ?? "-");
      return v.toLocaleString("zh-CN");
    }
    function formatSeconds(v) {
      if (typeof v !== "number") return String(v ?? "-");
      return `${v.toFixed(3)} s`;
    }
    async function fetchJson(url, options) {
      const response = await fetch(url, options);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "请求失败");
      return payload;
    }
    function setStatus(message, isError = false) {
      const root = document.getElementById("status");
      document.getElementById("statusText").textContent = message;
      root.classList.toggle("error", isError);
    }
    function updateMode() {
      const retrieveOnly = document.getElementById("retrieveOnlyInput").checked;
      document.getElementById("modeTitle").textContent = retrieveOnly ? "仅检索" : "RAG 回答";
      document.getElementById("runButton").textContent = retrieveOnly ? "运行检索" : "运行本地 RAG";
    }
    function renderConfig(config) {
      document.getElementById("methodSelect").innerHTML = config.methods.map((item) => `<option value="${escapeHtml(item.method)}">${escapeHtml(item.label)}</option>`).join("");
      document.getElementById("topKSelect").innerHTML = config.top_k_options.map((item) => `<option value="${item}">${item}</option>`).join("");
      document.getElementById("methodSelect").value = config.default_method;
      document.getElementById("topKSelect").value = String(config.default_top_k);
      document.getElementById("questionInput").value = "";
      document.getElementById("badges").innerHTML = "";
      document.getElementById("answer").innerHTML = `<article class="card empty"><div>等待运行</div></article>`;
      document.getElementById("summary").innerHTML = "";
      document.getElementById("evidence").innerHTML = "";
    }
    function renderResult(payload) {
      document.getElementById("badges").innerHTML = [
        payload.retrieve_only ? "模式：仅检索" : "模式：RAG 回答",
        `方法：${payload.method_label}`,
        `总耗时：${formatSeconds(payload.request_seconds)}`,
      ].map((item) => `<div class="badge">${escapeHtml(item)}</div>`).join("");
      document.getElementById("summary").innerHTML = [
        ["检索耗时", formatSeconds(payload.retrieval.query_seconds)],
        ["命中文档", formatNumber(payload.retrieval.hit_count)],
        ["检索方法", payload.method_label],
        [payload.retrieve_only ? "运行模式" : "生成耗时", payload.retrieve_only ? "Retrieve-Only" : formatSeconds(payload.generation.generation_seconds)],
      ].map(([label, value]) => `<article class="card"><div class="stat-label">${label}</div><div class="stat-value">${escapeHtml(value)}</div></article>`).join("");

      if (payload.generation) {
        document.getElementById("answer").innerHTML = `
          <article class="card answer">
            <div class="small">Answer</div>
            <p class="text">${escapeHtml(payload.generation.answer)}</p>
          </article>
        `;
      } else {
        document.getElementById("answer").innerHTML = `<article class="card answer"><div class="small">Retrieve-Only</div><p class="text">当前模式只返回检索证据，没有调用本地大模型。</p></article>`;
      }

      const hits = payload.retrieval.hits || [];
      if (!hits.length) {
        document.getElementById("evidence").innerHTML = `<article class="card empty"><div><div class="small">No Evidence</div><p class="text" style="margin-top:10px;">当前问题没有检索到证据片段。</p></div></article>`;
        return;
      }
      document.getElementById("evidence").innerHTML = `
        <div class="small">Evidence</div>
        <div class="evidence-list">
          ${hits.map((hit) => `
            <article class="card">
              <div class="ev-top">
                <div class="rank">#${hit.rank}</div>
                <div class="ev-meta">
                  <h3 class="ev-title">${escapeHtml(hit.title)}</h3>
                  <div class="ev-sub">doc_id=${escapeHtml(hit.doc_id)} | chunk_id=${escapeHtml(hit.chunk_id)} | paragraph_id=${escapeHtml(hit.paragraph_id)} | chunk_index=${escapeHtml(hit.chunk_index)}</div>
                  <div class="ev-sub">source=${escapeHtml(hit.source)} | source_path=${escapeHtml(hit.source_path)}</div>
                </div>
                <div class="score">score=${Number(hit.score).toFixed(6)}</div>
              </div>
              <p class="text">${escapeHtml(hit.text)}</p>
            </article>
          `).join("")}
        </div>
      `;
    }
    async function runQuery() {
      const question = document.getElementById("questionInput").value.trim();
      if (!question) {
        setStatus("请先输入问题", true);
        return;
      }
      const retrieveOnly = document.getElementById("retrieveOnlyInput").checked;
      const payload = {
        question,
        method: document.getElementById("methodSelect").value,
        top_k: Number(document.getElementById("topKSelect").value),
        retrieve_only: retrieveOnly,
        max_new_tokens: Number(document.getElementById("maxTokensInput").value),
        temperature: Number(document.getElementById("temperatureInput").value),
        top_p: Number(document.getElementById("topPInput").value),
      };
      const button = document.getElementById("runButton");
      button.disabled = true;
      setStatus(retrieveOnly ? "正在检索..." : "正在执行检索并调用本地模型...");
      try {
        const result = await fetchJson("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json; charset=utf-8" },
          body: JSON.stringify(payload),
        });
        renderResult(result);
        setStatus(retrieveOnly ? "检索完成" : "RAG 运行完成");
      } catch (error) {
        setStatus(error.message || "请求失败", true);
      } finally {
        button.disabled = false;
      }
    }
    async function bootstrap() {
      updateMode();
      document.getElementById("retrieveOnlyInput").addEventListener("change", updateMode);
      document.getElementById("runButton").addEventListener("click", runQuery);
      setStatus("正在加载配置...");
      const config = await fetchJson("/api/config");
      renderConfig(config);
      setStatus("等待输入");
    }
    window.addEventListener("DOMContentLoaded", () => {
      bootstrap().catch((error) => setStatus(error.message || "配置加载失败", true));
    });
  </script>
</body>
</html>
"""


METHOD_LABELS = {
    "bm25": "BM25 词法检索",
    "hnsw": "HNSW 向量检索",
    "hybrid": "Hybrid 混合检索",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地 RAG 网页服务。")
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
        help="检索 embedding 设备。",
    )
    parser.add_argument(
        "--allow-remote-files",
        action="store_true",
        help="允许从 Hugging Face 拉取模型；默认仅用本地缓存。",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="本地服务监听地址。",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8788,
        help="本地服务端口。",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只检查配置，不启动服务。",
    )
    return parser.parse_args()


class LocalRAGWebStore:
    def __init__(
        self,
        *,
        processed_data_dir: Path,
        vector_store_dir: Path,
        bm25_store_dir: Path | None,
        llm_model_name: str,
        llm_device: str | None,
        llm_local_files_only: bool,
        embedding_device: str | None,
    ) -> None:
        self.processed_data_dir = processed_data_dir
        self.vector_store_dir = vector_store_dir
        self.bm25_store_dir = bm25_store_dir
        self.llm_model_name = llm_model_name
        self.pipeline = LocalRAGPipeline(
            processed_data_dir=processed_data_dir,
            vector_store_dir=vector_store_dir,
            bm25_store_dir=bm25_store_dir,
            llm_model_name=llm_model_name,
            llm_device=llm_device,
            llm_local_files_only=llm_local_files_only,
            embedding_device=embedding_device,
        )
        self.lock = Lock()
        self.vector_manifest = self._load_vector_manifest()

    def _load_vector_manifest(self) -> dict[str, Any]:
        manifest_path = self.vector_store_dir / "vector_manifest.json"
        if not manifest_path.exists():
            return {}
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def build_config_payload(self) -> dict[str, Any]:
        return {
            "methods": [
                {"method": method, "label": label}
                for method, label in METHOD_LABELS.items()
            ],
            "top_k_options": [3, 5, 8],
            "default_top_k": 5,
            "default_method": "hybrid",
        }

    def handle_question(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload.get("question", "")).strip()
        if not question:
            raise ValueError("question 不能为空")

        method = str(payload.get("method", "hybrid")).strip().lower()
        if method not in METHOD_LABELS:
            raise ValueError(f"不支持的 method: {method}")

        try:
            top_k = int(payload.get("top_k", 5))
        except (TypeError, ValueError) as exc:
            raise ValueError("top_k 必须是整数") from exc
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        retrieve_only = bool(payload.get("retrieve_only", False))

        try:
            max_new_tokens = int(payload.get("max_new_tokens", 192))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_new_tokens 必须是整数") from exc
        max_new_tokens = max(32, min(512, max_new_tokens))

        try:
            temperature = float(payload.get("temperature", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("temperature 必须是数字") from exc
        temperature = max(0.0, min(2.0, temperature))

        try:
            top_p = float(payload.get("top_p", 0.9))
        except (TypeError, ValueError) as exc:
            raise ValueError("top_p 必须是数字") from exc
        top_p = max(0.1, min(1.0, top_p))

        request_start = perf_counter()
        with self.lock:
            if retrieve_only:
                retrieval = self.pipeline.retrieve(
                    method=method,
                    top_k=top_k,
                    question=question,
                )
                return {
                    "question": str(retrieval.query_text),
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "retrieve_only": True,
                    "request_seconds": round(perf_counter() - request_start, 6),
                    "retrieval": asdict(retrieval),
                    "generation": None,
                }

            response = self.pipeline.answer_question(
                method=method,
                top_k=top_k,
                question=question,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            response["method_label"] = METHOD_LABELS[method]
            response["retrieve_only"] = False
            response["request_seconds"] = round(perf_counter() - request_start, 6)
            return response


def build_handler(store: LocalRAGWebStore):
    class LocalRAGHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._write_html(INDEX_HTML)
                return
            if self.path == "/api/config":
                self._write_json(store.build_config_payload())
                return
            self._write_json({"error": "未找到资源"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/ask":
                self._write_json({"error": "未找到资源"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError("请求体必须是 JSON object")
                self._write_json(store.handle_question(payload))
            except Exception as exc:
                self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _write_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return LocalRAGHandler


def main() -> None:
    args = parse_args()
    store = LocalRAGWebStore(
        processed_data_dir=args.processed_data_dir,
        vector_store_dir=args.vector_store_dir,
        bm25_store_dir=args.bm25_store_dir,
        llm_model_name=args.model_name,
        llm_device=args.device,
        llm_local_files_only=not args.allow_remote_files,
        embedding_device=args.embedding_device,
    )

    if args.check:
        print(json.dumps(store.build_config_payload(), ensure_ascii=False, indent=2))
        return

    server = ThreadingHTTPServer((args.host, args.port), build_handler(store))
    print(f"[local-rag-web] http://{args.host}:{args.port}")
    print("[local-rag-web] 按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[local-rag-web] 服务已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
