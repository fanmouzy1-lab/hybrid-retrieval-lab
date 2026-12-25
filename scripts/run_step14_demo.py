from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]


def _resolve_default_formal_result_dir() -> Path:
    hybrid_root = ROOT / "experiments" / "hybrid_retrieval"
    if hybrid_root.exists():
        candidates = sorted(
            (path for path in hybrid_root.iterdir() if path.is_dir() and path.name.startswith("hybrid_run_")),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]

    return (
        ROOT
        / "experiments"
        / "formal_algorithm"
        / "step13_run_20260403_231743"
        / "01_method_comparison"
    )


DEFAULT_FORMAL_RESULT_DIR = _resolve_default_formal_result_dir()


def _resolve_default_algorithm_result_dir() -> Path:
    algorithm_root = ROOT / "experiments" / "formal_algorithm"
    if algorithm_root.exists():
        candidates = sorted(
            (path for path in algorithm_root.iterdir() if path.is_dir() and path.name.startswith("step13_run_")),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return algorithm_root / "step13_run_20260403_231743"


DEFAULT_ALGORITHM_RESULT_DIR = _resolve_default_algorithm_result_dir()
DEFAULT_QUERY_METADATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "medical_retrieval"
    / "vector_store"
    / "query_metadata.jsonl"
)
DEFAULT_VECTOR_MANIFEST_PATH = (
    ROOT
    / "data"
    / "processed"
    / "medical_retrieval"
    / "vector_store"
    / "vector_manifest.json"
)

METHOD_LABELS = {
    "bm25": "BM25",
    "brute_force": "Brute-Force",
    "single_layer_ann": "单层图 ANN",
    "hnsw": "HNSW",
    "hybrid": "Hybrid",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 14 步系统层展示本地服务。")
    parser.add_argument(
        "--formal-result-dir",
        type=Path,
        default=DEFAULT_FORMAL_RESULT_DIR,
        help="正式系统线实验结果目录；默认取最新的 hybrid_retrieval 结果目录",
    )
    parser.add_argument(
        "--query-metadata",
        type=Path,
        default=DEFAULT_QUERY_METADATA_PATH,
        help="正式 query 元数据文件",
    )
    parser.add_argument(
        "--vector-manifest",
        type=Path,
        default=DEFAULT_VECTOR_MANIFEST_PATH,
        help="正式向量库清单文件",
    )
    parser.add_argument(
        "--algorithm-result-dir",
        type=Path,
        default=DEFAULT_ALGORITHM_RESULT_DIR,
        help="正式算法线实验结果目录；默认取最新的 formal_algorithm 结果目录",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="本地服务监听地址",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="本地服务端口",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只检查展示数据是否可加载，不启动服务",
    )
    return parser.parse_args()


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            raw = line.strip()
            if not raw:
                continue
            records.append(json.loads(raw))
    return records


def load_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _float_value(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value in (None, ""):
        return default
    return float(value)


def shorten_dataset_name(value: Any) -> str:
    text = str(value)
    if "/" not in text:
        return text
    return text.rsplit("/", maxsplit=1)[-1]


def available_top_k_options(max_top_k: int) -> list[int]:
    options = [item for item in (1, 5, 10) if item <= max_top_k]
    if max_top_k not in options:
        options.append(max_top_k)
    return options


def pick_best_row(rows: list[dict[str, Any]], x_key: str) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(
        rows,
        key=lambda row: (
            _float_value(row, "recall_at_10"),
            _float_value(row, "recall_at_5"),
            _float_value(row, "recall_at_1"),
            -_float_value(row, "avg_query_seconds"),
            -_float_value(row, "avg_build_seconds"),
            -_float_value(row, x_key),
        ),
    )


def load_algorithm_summary(algorithm_result_dir: Path) -> dict[str, Any]:
    method_rows = load_csv_rows(algorithm_result_dir / "01_method_comparison" / "summary.csv")
    ef_rows = load_csv_rows(algorithm_result_dir / "02_ef_search_sweep" / "sweep_summary.csv")
    m_rows = load_csv_rows(algorithm_result_dir / "03_M_sweep" / "sweep_summary.csv")
    efc_rows = load_csv_rows(algorithm_result_dir / "04_ef_construction_sweep" / "sweep_summary.csv")
    scale_rows = load_csv_rows(algorithm_result_dir / "05_data_scale_sweep" / "sweep_summary.csv")

    largest_scale = max(int(row["corpus_size"]) for row in scale_rows) if scale_rows else 0
    full_scale_rows = [row for row in scale_rows if int(row["corpus_size"]) == largest_scale]

    return {
        "result_dir": str(algorithm_result_dir),
        "method_comparison": method_rows,
        "best_ef_search": pick_best_row(ef_rows, "ef_search"),
        "best_M": pick_best_row(m_rows, "M"),
        "best_ef_construction": pick_best_row(efc_rows, "ef_construction"),
        "full_scale_rows": full_scale_rows,
    }


class Step14DemoStore:
    def __init__(
        self,
        *,
        formal_result_dir: Path,
        algorithm_result_dir: Path,
        query_metadata_path: Path,
        vector_manifest_path: Path,
    ) -> None:
        self.formal_result_dir = formal_result_dir
        self.algorithm_result_dir = algorithm_result_dir
        self.query_metadata_path = query_metadata_path
        self.vector_manifest_path = vector_manifest_path

        self.config = self._load_config()
        self.algorithm_summary = load_algorithm_summary(self.algorithm_result_dir)
        self.vector_manifest = self._load_vector_manifest()
        self.query_lookup = self._load_query_lookup()
        self.method_order = [str(item) for item in self.config["methods"]]
        self.query_ids = [str(item) for item in self.config["query_ids"]]
        self.result_lookup = self._load_result_lookup()
        self.max_top_k = self._resolve_max_top_k()

    def _load_config(self) -> dict[str, Any]:
        config_path = self.formal_result_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"未找到正式实验配置文件: {config_path}")
        return json.loads(config_path.read_text(encoding="utf-8"))

    def _load_vector_manifest(self) -> dict[str, Any]:
        if not self.vector_manifest_path.exists():
            return {}
        return json.loads(self.vector_manifest_path.read_text(encoding="utf-8"))

    def _load_query_lookup(self) -> dict[str, dict[str, Any]]:
        query_records = load_jsonl_records(self.query_metadata_path)
        return {str(record["query_id"]): record for record in query_records}

    def _load_result_lookup(self) -> dict[str, dict[str, dict[str, Any]]]:
        result_lookup: dict[str, dict[str, dict[str, Any]]] = {}
        raw_result_root = self.formal_result_dir / "raw_results"
        top_k = int(self.config["top_k"])
        for method in self.method_order:
            method_dir = raw_result_root / method
            method_results: dict[str, dict[str, Any]] = {}
            for query_id in self.query_ids:
                result_path = method_dir / f"query_{query_id}_top{top_k}.json"
                if not result_path.exists():
                    raise FileNotFoundError(f"未找到结果文件: {result_path}")
                method_results[query_id] = json.loads(result_path.read_text(encoding="utf-8"))
            result_lookup[method] = method_results
        return result_lookup

    def _resolve_max_top_k(self) -> int:
        sample_method = self.method_order[0]
        sample_query_id = self.query_ids[0]
        sample_result = self.result_lookup[sample_method][sample_query_id]
        return int(sample_result["top_k"])

    def build_config_payload(self) -> dict[str, Any]:
        queries: list[dict[str, Any]] = []
        for query_id in self.query_ids:
            record = self.query_lookup.get(query_id)
            if record is None:
                continue
            queries.append(
                {
                    "query_id": query_id,
                    "text": str(record["text"]),
                    "char_count": int(record["char_count"]),
                }
            )

        corpus_count = self.vector_manifest.get("corpus_count", "-")
        vector_dim = self.vector_manifest.get("corpus_vector_dim", "-")

        return {
            "title": "中文知识库混合检索系统展示",
            "subtitle": "系统层主界面：BM25 / HNSW / Hybrid",
            "dataset_name": shorten_dataset_name("mteb/MedicalRetrieval"),
            "data_scope": {
                "corpus_count": corpus_count,
                "formal_query_count": len(queries),
                "vector_dim": vector_dim,
            },
            "top_k_options": available_top_k_options(self.max_top_k),
            "default_top_k": 5 if self.max_top_k >= 5 else self.max_top_k,
            "default_method": "hybrid" if "hybrid" in self.method_order else self.method_order[0],
            "methods": [
                {
                    "method": method,
                    "label": METHOD_LABELS.get(method, method),
                }
                for method in self.method_order
            ],
            "method_defaults": {
                method: self.result_lookup[method][self.query_ids[0]].get("method_params", {})
                for method in self.method_order
            },
            "algorithm_summary": self.algorithm_summary,
            "queries": queries,
            "formal_result_note": "静态结果",
        }

    def get_single_result(self, *, method: str, query_id: str, top_k: int) -> dict[str, Any]:
        self._validate_method(method)
        self._validate_query_id(query_id)
        safe_top_k = self._normalize_top_k(top_k)

        result = deepcopy(self.result_lookup[method][query_id])
        result["top_k"] = safe_top_k
        result["hits"] = result["hits"][:safe_top_k]
        result["hit_count"] = len(result["hits"])
        result["method_label"] = METHOD_LABELS.get(method, method)
        return result

    def get_compare_result(self, *, query_id: str, top_k: int) -> dict[str, Any]:
        self._validate_query_id(query_id)
        safe_top_k = self._normalize_top_k(top_k)
        record = self.query_lookup[query_id]

        results = [
            self.get_single_result(method=method, query_id=query_id, top_k=safe_top_k)
            for method in self.method_order
        ]
        return {
            "query_id": query_id,
            "query_text": str(record["text"]),
            "top_k": safe_top_k,
            "results": results,
        }

    def _validate_method(self, method: str) -> None:
        if method not in self.method_order:
            raise ValueError(f"不支持的检索方法: {method}")

    def _validate_query_id(self, query_id: str) -> None:
        if query_id not in self.query_ids:
            raise ValueError(f"不支持的 query_id: {query_id}")

    def _normalize_top_k(self, top_k: int) -> int:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        return min(top_k, self.max_top_k)


def build_handler(store: Step14DemoStore):
    class DemoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._write_html(INDEX_HTML)
                return
            if parsed.path == "/api/config":
                self._write_json(store.build_config_payload())
                return
            if parsed.path == "/api/search":
                try:
                    params = parse_qs(parsed.query)
                    method = _require_param(params, "method")
                    query_id = _require_param(params, "query_id")
                    top_k = int(_require_param(params, "top_k"))
                    payload = store.get_single_result(
                        method=method,
                        query_id=query_id,
                        top_k=top_k,
                    )
                    self._write_json(payload)
                except Exception as exc:
                    self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            if parsed.path == "/api/compare":
                try:
                    params = parse_qs(parsed.query)
                    query_id = _require_param(params, "query_id")
                    top_k = int(_require_param(params, "top_k"))
                    payload = store.get_compare_result(
                        query_id=query_id,
                        top_k=top_k,
                    )
                    self._write_json(payload)
                except Exception as exc:
                    self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            self._write_json({"error": "未找到资源"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_html(self, html: str) -> None:
            encoded = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _write_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return DemoHandler


def _require_param(params: dict[str, list[str]], key: str) -> str:
    values = params.get(key)
    if not values or not values[0]:
        raise ValueError(f"缺少参数: {key}")
    return values[0]


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>中文知识库混合检索系统展示</title>
  <style>
    :root {
      --bg: #f4efe6;
      --panel: rgba(255, 250, 242, 0.92);
      --line: #d7cab8;
      --text: #1f2a2e;
      --muted: #6b7472;
      --accent: #0f6c6d;
      --accent-soft: #d7ece8;
      --warm: #945c2d;
      --shadow: 0 20px 60px rgba(31, 42, 46, 0.08);
      --radius: 18px;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(circle at top left, rgba(15, 108, 109, 0.08), transparent 28%),
        radial-gradient(circle at bottom right, rgba(148, 92, 45, 0.08), transparent 30%),
        linear-gradient(180deg, #f8f3eb 0%, var(--bg) 100%);
      color: var(--text);
      font-family: "Source Han Sans SC", "Noto Sans SC", "PingFang SC", "Microsoft YaHei UI", sans-serif;
    }

    .page {
      width: min(1200px, calc(100vw - 32px));
      margin: 24px auto 40px;
    }

    .hero {
      background: linear-gradient(135deg, rgba(255, 250, 242, 0.98), rgba(244, 239, 230, 0.9));
      border: 1px solid rgba(15, 108, 109, 0.14);
      border-radius: 28px;
      box-shadow: var(--shadow);
      padding: 28px;
      position: relative;
      overflow: hidden;
    }

    .hero::after {
      content: "";
      position: absolute;
      right: -40px;
      top: -40px;
      width: 180px;
      height: 180px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(15, 108, 109, 0.18), rgba(15, 108, 109, 0));
    }

    .eyebrow {
      display: inline-block;
      padding: 6px 12px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }

    h1 {
      margin: 14px 0 10px;
      font-size: clamp(30px, 4vw, 44px);
      line-height: 1.1;
      font-family: "Source Han Serif SC", "Noto Serif SC", "STSong", serif;
      font-weight: 700;
    }

    .subtitle {
      margin: 0;
      color: var(--muted);
      max-width: 760px;
      line-height: 1.7;
      font-size: 15px;
    }

    .stats {
      margin-top: 22px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
    }

    .stat {
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: rgba(255, 255, 255, 0.56);
      padding: 16px 18px;
    }

    .stat-label {
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .stat-value {
      margin-top: 8px;
      font-size: 28px;
      font-weight: 700;
      color: var(--text);
    }

    .stat-value-compact {
      font-size: clamp(18px, 2.2vw, 24px);
      line-height: 1.2;
      overflow-wrap: anywhere;
    }

    .layout {
      margin-top: 24px;
      display: grid;
      grid-template-columns: 340px minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 24px;
      box-shadow: var(--shadow);
      padding: 22px;
    }

    .panel h2 {
      margin: 0 0 16px;
      font-size: 18px;
    }

    .field {
      display: grid;
      gap: 8px;
      margin-bottom: 16px;
    }

    .field label {
      font-size: 13px;
      color: var(--muted);
      font-weight: 700;
    }

    select,
    button {
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--line);
      padding: 12px 14px;
      font-size: 14px;
      font-family: inherit;
    }

    select {
      background: rgba(255, 255, 255, 0.9);
      color: var(--text);
    }

    button {
      cursor: pointer;
      transition: transform 120ms ease, background 120ms ease, border-color 120ms ease;
    }

    button:hover {
      transform: translateY(-1px);
    }

    .primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 700;
    }

    .secondary {
      background: #fff;
      color: var(--text);
      font-weight: 700;
    }

    .hint {
      margin: 10px 0 0;
      color: var(--muted);
      line-height: 1.6;
      font-size: 13px;
    }

    .advanced-panel {
      margin-top: 18px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.68);
      padding: 14px 16px;
    }

    .advanced-panel summary {
      cursor: pointer;
      font-weight: 700;
      color: var(--text);
    }

    .advanced-grid {
      display: grid;
      gap: 10px;
      margin-top: 12px;
    }

    .advanced-card {
      border: 1px solid var(--line);
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.72);
      padding: 12px 14px;
    }

    .advanced-title {
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .advanced-value {
      margin-top: 6px;
      font-size: 18px;
      font-weight: 700;
    }

    .advanced-line {
      margin-top: 6px;
      font-size: 13px;
      line-height: 1.7;
      color: var(--muted);
    }

    .advanced-method-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 12px;
    }

    .advanced-method-card {
      border: 1px solid rgba(15, 108, 109, 0.14);
      border-radius: 14px;
      background: rgba(15, 108, 109, 0.04);
      padding: 12px 14px;
    }

    .advanced-method-note {
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.6;
    }

    .result-shell {
      display: grid;
      gap: 18px;
    }

    .summary-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
    }

    .summary-card {
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.72);
      padding: 14px 16px;
    }

    .summary-title {
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }

    .summary-value {
      margin-top: 8px;
      font-size: 24px;
      font-weight: 700;
    }

    .result-header {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: flex-start;
      padding-bottom: 12px;
      border-bottom: 1px dashed var(--line);
    }

    .result-method {
      font-size: 22px;
      font-weight: 700;
    }

    .result-query {
      margin-top: 6px;
      color: var(--muted);
      line-height: 1.7;
      font-size: 14px;
    }

    .param-box {
      min-width: 220px;
      border-radius: 16px;
      background: rgba(15, 108, 109, 0.06);
      padding: 12px 14px;
      border: 1px solid rgba(15, 108, 109, 0.12);
      font-size: 13px;
      line-height: 1.7;
    }

    .hit-list,
    .compare-grid {
      display: grid;
      gap: 14px;
    }

    .compare-grid {
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    }

    .compare-grid.three-up {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }

    .hit-card {
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.8);
      padding: 18px;
    }

    .hit-meta {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }

    .rank-badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 40px;
      height: 40px;
      border-radius: 50%;
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 700;
      flex-shrink: 0;
    }

    .score {
      color: var(--warm);
      font-weight: 700;
      font-size: 14px;
    }

    .hit-title {
      margin: 0;
      font-size: 16px;
      font-weight: 700;
    }

    .source-line {
      margin: 8px 0 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
    }

    .hit-text {
      margin: 12px 0 0;
      line-height: 1.8;
      font-size: 14px;
    }

    .placeholder {
      min-height: 320px;
      display: grid;
      place-items: center;
      text-align: center;
      color: var(--muted);
      line-height: 1.8;
      padding: 24px;
      border: 1px dashed var(--line);
      border-radius: 20px;
      background: rgba(255, 255, 255, 0.42);
    }

    .loading {
      color: var(--accent);
      font-weight: 700;
    }

    .error {
      color: #8d1f1f;
      font-weight: 700;
    }

    @media (max-width: 960px) {
      .layout {
        grid-template-columns: 1fr;
      }

      .advanced-method-grid,
      .compare-grid.three-up {
        grid-template-columns: 1fr;
      }

      .result-header {
        flex-direction: column;
      }

      .param-box {
        min-width: 0;
        width: 100%;
      }
    }
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <div class="eyebrow">检索展示</div>
      <h1 id="heroTitle">混合检索系统展示</h1>
      <p class="subtitle" id="heroSubtitle">正在加载展示配置...</p>
      <div class="stats" id="stats"></div>
    </section>

    <section class="layout">
      <aside class="panel">
        <h2>检索控制区</h2>
        <div class="field">
          <label for="querySelect">选择 Query</label>
          <select id="querySelect"></select>
        </div>
        <div class="field">
          <label for="methodSelect">检索方法</label>
          <select id="methodSelect"></select>
        </div>
        <div class="field">
          <label for="topKSelect">Top-K</label>
          <select id="topKSelect"></select>
        </div>
        <div class="field">
          <button class="primary" id="singleSearchBtn">检索当前方法</button>
        </div>
        <div class="field">
          <button class="secondary" id="compareBtn">三方法对比</button>
        </div>
        <p class="hint" id="formalNote"></p>
        <details class="advanced-panel">
          <summary>高级模式：算法线摘要</summary>
          <div id="advancedSummary" class="advanced-grid"></div>
        </details>
      </aside>

      <main class="panel">
        <h2>检索结果区</h2>
        <div id="resultContainer" class="result-shell">
          <div class="placeholder">
            选择一个正式 query 后，点击“检索当前方法”或“三方法对比”。<br />
            页面展示 top-k 结果、来源信息和查询耗时。
          </div>
        </div>
      </main>
    </section>
  </div>

  <script>
    const state = {
      config: null,
    };

    async function fetchJson(url) {
      const response = await fetch(url);
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "请求失败");
      }
      return payload;
    }

    function formatNumber(value) {
      if (typeof value !== "number") {
        return value;
      }
      return value.toLocaleString("zh-CN");
    }

    function formatSeconds(value) {
      return `${Number(value).toFixed(6)} s`;
    }

    function formatDatasetName(value) {
      const text = String(value ?? "");
      if (!text.includes("/")) {
        return text;
      }
      return text.split("/").at(-1) || text;
    }

    function createStats(config) {
      const stats = [
        { label: "数据集", value: config.dataset_name },
        { label: "规模", value: formatNumber(config.data_scope.corpus_count) },
        { label: "展示 Query", value: formatNumber(config.data_scope.formal_query_count) },
        { label: "向量维度", value: formatNumber(config.data_scope.vector_dim) },
      ];
      stats[0].value = formatDatasetName(stats[0].value);
      stats[0].compact = true;
      const root = document.getElementById("stats");
      root.innerHTML = stats.map((item) => `
        <div class="stat">
          <div class="stat-label">${item.label}</div>
          <div class="${item.compact ? "stat-value stat-value-compact" : "stat-value"}">${escapeHtml(item.value)}</div>
        </div>
      `).join("");
    }

    function fillSelect(select, items, getValue, getLabel, selectedValue) {
      select.innerHTML = items.map((item) => {
        const value = getValue(item);
        const selected = String(value) === String(selectedValue) ? "selected" : "";
        return `<option value="${value}" ${selected}>${getLabel(item)}</option>`;
      }).join("");
    }

    function escapeHtml(text) {
      return String(text)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function renderHits(hits) {
      return `
        <div class="hit-list">
          ${hits.map((hit) => `
            <article class="hit-card">
              <div class="hit-meta">
                <div style="display:flex; gap:12px; align-items:center;">
                  <div class="rank-badge">#${hit.rank}</div>
                  <div>
                    <h3 class="hit-title">${escapeHtml(hit.title)}</h3>
                    <div class="source-line">
                      来源：${escapeHtml(hit.source)} |
                      doc_id=${escapeHtml(hit.doc_id)} |
                      chunk_id=${escapeHtml(hit.chunk_id)}
                    </div>
                    <div class="source-line">
                      paragraph_id=${hit.paragraph_id} |
                      chunk_index=${hit.chunk_index} |
                      source_path=${escapeHtml(hit.source_path)}
                    </div>
                  </div>
                </div>
                <div class="score">score=${Number(hit.score).toFixed(6)}</div>
              </div>
              <p class="hit-text">${escapeHtml(hit.text)}</p>
            </article>
          `).join("")}
        </div>
      `;
    }

    function renderMethodParams(methodParams) {
      const entries = Object.entries(methodParams || {});
      if (entries.length === 0) {
        return "method_params: 默认";
      }
      return entries.map(([key, value]) => `${key}=${value}`).join("<br />");
    }

    function renderAlgorithmSummary(summary) {
      const root = document.getElementById("advancedSummary");
      if (!summary) {
        root.innerHTML = `<div class="advanced-line">未找到算法线正式实验摘要。</div>`;
        return;
      }

      const methodRows = summary.method_comparison || [];
      const hnswRow = methodRows.find((row) => row.method === "hnsw");
      const bruteRow = methodRows.find((row) => row.method === "brute_force");
      const singleRow = methodRows.find((row) => row.method === "single_layer_ann");
      const bestEf = summary.best_ef_search || {};
      const bestM = summary.best_M || {};
      const bestEfc = summary.best_ef_construction || {};
      const fullScaleRows = summary.full_scale_rows || [];
      const fullScaleHnsw = fullScaleRows.find((row) => row.method === "hnsw");
      const fullScaleBrute = fullScaleRows.find((row) => row.method === "brute_force");
      const methodCards = [
        { label: "Brute-Force", row: bruteRow, note: "Exact baseline" },
        { label: "Single-Layer ANN", row: singleRow, note: "Transition prototype" },
        { label: "HNSW", row: hnswRow, note: "Final method" },
      ].map((item) => `
        <article class="advanced-method-card">
          <div class="advanced-title">${item.label}</div>
          <div class="advanced-value">${Number(item.row?.recall_at_10 || 0).toFixed(4)}</div>
          <div class="advanced-line">Recall@10</div>
          <div class="advanced-line">query=${formatSeconds(item.row?.avg_query_seconds || 0)}</div>
          <div class="advanced-line">build=${formatSeconds(item.row?.avg_build_seconds || 0)}</div>
          <div class="advanced-method-note">${item.note}</div>
        </article>
      `).join("");

      root.innerHTML = `
        <section class="advanced-card">
          <div class="advanced-title">三方法对比</div>
          <div class="advanced-value">HNSW 与 brute-force 同召回</div>
          <div class="advanced-line">
            HNSW Recall@10=${Number(hnswRow?.recall_at_10 || 0).toFixed(4)}，
            brute-force Recall@10=${Number(bruteRow?.recall_at_10 || 0).toFixed(4)}，
            single-layer ANN Recall@10=${Number(singleRow?.recall_at_10 || 0).toFixed(4)}
          </div>
        </section>
        <section class="advanced-card">
          <div class="advanced-title">默认参数</div>
          <div class="advanced-value">efSearch=${bestEf.ef_search || "-"} / M=${bestM.M || "-"}</div>
          <div class="advanced-line">
            efConstruction=${bestEfc.ef_construction || "-"}；
            当前结论是 M=16 更均衡，efSearch=200 召回最好。
          </div>
        </section>
        <section class="advanced-card">
          <div class="advanced-title">全量规模</div>
          <div class="advanced-value">HNSW 明显更快</div>
          <div class="advanced-line">
            全量 ${fullScaleHnsw?.corpus_size || "-"} 条下，
            HNSW query=${formatSeconds(fullScaleHnsw?.avg_query_seconds || 0)}，
            brute-force query=${formatSeconds(fullScaleBrute?.avg_query_seconds || 0)}
          </div>
        </section>
      `;
      const firstCard = root.querySelector(".advanced-card");
      if (firstCard) {
        firstCard.insertAdjacentHTML("beforeend", `<div class="advanced-method-grid">${methodCards}</div>`);
      }
    }

    function renderSingleResult(result) {
      const container = document.getElementById("resultContainer");
      container.innerHTML = `
        <section class="summary-strip">
          <div class="summary-card">
            <div class="summary-title">检索方法</div>
            <div class="summary-value">${escapeHtml(result.method_label)}</div>
          </div>
          <div class="summary-card">
            <div class="summary-title">Query 耗时</div>
            <div class="summary-value">${formatSeconds(result.query_seconds)}</div>
          </div>
          <div class="summary-card">
            <div class="summary-title">Build 耗时</div>
            <div class="summary-value">${formatSeconds(result.build_seconds)}</div>
          </div>
          <div class="summary-card">
            <div class="summary-title">命中数量</div>
            <div class="summary-value">${result.hit_count}</div>
          </div>
        </section>
        <section>
          <div class="result-header">
            <div>
              <div class="result-method">${escapeHtml(result.method_label)}</div>
              <div class="result-query">query_id=${escapeHtml(result.query_id)}<br />${escapeHtml(result.query_text)}</div>
            </div>
            <div class="param-box">${renderMethodParams(result.method_params)}</div>
          </div>
          <div style="margin-top:16px;">
            ${renderHits(result.hits)}
          </div>
        </section>
      `;
    }

    function renderCompareResult(payload) {
      const container = document.getElementById("resultContainer");
      const summaryCards = payload.results.map((result) => `
        <div class="summary-card">
          <div class="summary-title">${escapeHtml(result.method_label)}</div>
          <div class="summary-value">${formatSeconds(result.query_seconds)}</div>
          <div class="hint" style="margin-top:8px;">build=${formatSeconds(result.build_seconds)}<br />hits=${result.hit_count}</div>
        </div>
      `).join("");

      const compareColumns = payload.results.map((result) => `
        <section class="hit-card">
          <div class="result-header" style="padding-bottom:10px;">
            <div>
              <div class="result-method" style="font-size:18px;">${escapeHtml(result.method_label)}</div>
              <div class="result-query" style="margin-top:4px;">
                query=${formatSeconds(result.query_seconds)} | build=${formatSeconds(result.build_seconds)}
              </div>
            </div>
            <div class="param-box">${renderMethodParams(result.method_params)}</div>
          </div>
          <div style="margin-top:14px;">
            ${renderHits(result.hits)}
          </div>
        </section>
      `).join("");
      const compareGridClass = payload.results.length === 3 ? "compare-grid three-up" : "compare-grid";

      container.innerHTML = `
        <section class="summary-strip">${summaryCards}</section>
        <section>
          <div class="result-header">
            <div>
              <div class="result-method">三方法对比</div>
              <div class="result-query">query_id=${escapeHtml(payload.query_id)}<br />${escapeHtml(payload.query_text)}</div>
            </div>
            <div class="param-box">top_k=${payload.top_k}<br />展示口径：正式实验三方法对比结果</div>
          </div>
          <div class="${compareGridClass}" style="margin-top:16px;">
            ${compareColumns}
          </div>
        </section>
      `;
    }

    function renderLoading(message) {
      document.getElementById("resultContainer").innerHTML = `
        <div class="placeholder loading">${escapeHtml(message)}</div>
      `;
    }

    function renderError(message) {
      document.getElementById("resultContainer").innerHTML = `
        <div class="placeholder error">${escapeHtml(message)}</div>
      `;
    }

    async function loadConfig() {
      const config = await fetchJson("/api/config");
      state.config = config;

      document.getElementById("heroTitle").textContent = config.title;
      document.getElementById("heroSubtitle").textContent = config.formal_result_note;
      document.getElementById("formalNote").textContent = config.formal_result_note;

      createStats(config);
      renderAlgorithmSummary(config.algorithm_summary);

      fillSelect(
        document.getElementById("querySelect"),
        config.queries,
        (item) => item.query_id,
        (item) => `${item.query_id} | ${item.text}`,
        config.queries[0]?.query_id
      );

      fillSelect(
        document.getElementById("methodSelect"),
        config.methods,
        (item) => item.method,
        (item) => item.label,
        config.default_method
      );

      fillSelect(
        document.getElementById("topKSelect"),
        config.top_k_options,
        (item) => item,
        (item) => `top-${item}`,
        config.default_top_k
      );
    }

    function currentSelection() {
      return {
        query_id: document.getElementById("querySelect").value,
        method: document.getElementById("methodSelect").value,
        top_k: document.getElementById("topKSelect").value,
      };
    }

    async function runSingleSearch() {
      const selection = currentSelection();
      renderLoading("正在读取当前方法结果...");
      try {
        const result = await fetchJson(
          `/api/search?method=${encodeURIComponent(selection.method)}&query_id=${encodeURIComponent(selection.query_id)}&top_k=${encodeURIComponent(selection.top_k)}`
        );
        renderSingleResult(result);
      } catch (error) {
        renderError(error.message);
      }
    }

    async function runCompareSearch() {
      const selection = currentSelection();
      renderLoading("正在读取三方法对比结果...");
      try {
        const payload = await fetchJson(
          `/api/compare?query_id=${encodeURIComponent(selection.query_id)}&top_k=${encodeURIComponent(selection.top_k)}`
        );
        renderCompareResult(payload);
      } catch (error) {
        renderError(error.message);
      }
    }

    async function bootstrap() {
      try {
        await loadConfig();
        document.getElementById("singleSearchBtn").addEventListener("click", runSingleSearch);
        document.getElementById("compareBtn").addEventListener("click", runCompareSearch);
      } catch (error) {
        renderError(error.message);
      }
    }

    bootstrap();
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    store = Step14DemoStore(
        formal_result_dir=args.formal_result_dir,
        algorithm_result_dir=args.algorithm_result_dir,
        query_metadata_path=args.query_metadata,
        vector_manifest_path=args.vector_manifest,
    )

    if args.check:
        payload = store.build_config_payload()
        print(
            json.dumps(
                {
                    "formal_result_dir": str(args.formal_result_dir),
                    "query_count": len(payload["queries"]),
                    "methods": [item["method"] for item in payload["methods"]],
                    "top_k_options": payload["top_k_options"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    handler = build_handler(store)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[step14-demo] http://{args.host}:{args.port}")
    print("[step14-demo] 按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[step14-demo] 服务已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
