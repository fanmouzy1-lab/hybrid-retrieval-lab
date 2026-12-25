from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, urlparse

import run_step14_demo as static_demo

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.hnsw_search import HNSWRetriever

DEFAULT_RUNTIME_OUTPUT_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "medical_retrieval"
    / "step14_demo_live"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 14 步系统层展示本地服务（实时检索版）。")
    parser.add_argument(
        "--formal-result-dir",
        type=Path,
        default=static_demo.DEFAULT_FORMAL_RESULT_DIR,
        help="正式系统线实验结果目录，用于读取默认参数和 query 列表",
    )
    parser.add_argument(
        "--query-metadata",
        type=Path,
        default=static_demo.DEFAULT_QUERY_METADATA_PATH,
        help="正式 query 元数据文件",
    )
    parser.add_argument(
        "--vector-manifest",
        type=Path,
        default=static_demo.DEFAULT_VECTOR_MANIFEST_PATH,
        help="正式向量库清单文件",
    )
    parser.add_argument(
        "--algorithm-result-dir",
        type=Path,
        default=static_demo.DEFAULT_ALGORITHM_RESULT_DIR,
        help="正式算法线实验结果目录；默认取最新的 formal_algorithm 结果目录",
    )
    parser.add_argument(
        "--runtime-output-root",
        type=Path,
        default=DEFAULT_RUNTIME_OUTPUT_ROOT,
        help="实时检索结果输出目录",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="本地服务监听地址",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8775,
        help="本地服务端口",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只检查展示数据是否可加载，不启动服务",
    )
    parser.add_argument(
        "--skip-prebuild-hnsw",
        action="store_true",
        help="跳过启动时预构建 HNSW 索引",
    )
    return parser.parse_args()


class Step14LiveDemoStore:
    def __init__(
        self,
        *,
        formal_result_dir: Path,
        algorithm_result_dir: Path,
        query_metadata_path: Path,
        vector_manifest_path: Path,
        runtime_output_root: Path,
        prebuild_hnsw: bool,
    ) -> None:
        self.formal_result_dir = formal_result_dir
        self.algorithm_result_dir = algorithm_result_dir
        self.query_metadata_path = query_metadata_path
        self.vector_manifest_path = vector_manifest_path
        self.runtime_output_root = runtime_output_root
        self.vector_store_dir = vector_manifest_path.parent

        self.config = self._load_config()
        self.algorithm_summary = static_demo.load_algorithm_summary(self.algorithm_result_dir)
        self.vector_manifest = self._load_vector_manifest()
        self.query_lookup = self._load_query_lookup()
        self.method_order = [str(item) for item in self.config["methods"]]
        self.query_ids = [str(item) for item in self.config["query_ids"]]
        self.max_top_k = int(self.config.get("top_k", 10))
        self.method_defaults = self._build_method_defaults()
        self.hnsw_lock = Lock()
        self.hnsw_retriever: HNSWRetriever | None = None
        self.hnsw_ready = False

        if prebuild_hnsw:
            self._ensure_hnsw_retriever()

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
        query_records = static_demo.load_jsonl_records(self.query_metadata_path)
        return {str(record["query_id"]): record for record in query_records}

    def _build_method_defaults(self) -> dict[str, dict[str, Any]]:
        method_defaults: dict[str, dict[str, Any]] = {}
        for method in self.method_order:
            method_defaults[method] = dict(self.config.get(method, {}))
        return method_defaults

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
            "subtitle": "系统层主界面（实时检索版）",
            "dataset_name": static_demo.shorten_dataset_name("mteb/MedicalRetrieval"),
            "data_scope": {
                "corpus_count": corpus_count,
                "formal_query_count": len(queries),
                "vector_dim": vector_dim,
            },
            "top_k_options": static_demo.available_top_k_options(self.max_top_k),
            "default_top_k": 5 if self.max_top_k >= 5 else self.max_top_k,
            "default_method": "hybrid" if "hybrid" in self.method_order else self.method_order[0],
            "methods": [
                {
                    "method": method,
                    "label": static_demo.METHOD_LABELS.get(method, method),
                }
                for method in self.method_order
            ],
            "method_defaults": self.method_defaults,
            "algorithm_summary": self.algorithm_summary,
            "queries": queries,
            "formal_result_note": "实时调用",
        }

    def get_single_result(self, *, method: str, query_id: str, top_k: int) -> dict[str, Any]:
        self._validate_method(method)
        self._validate_query_id(query_id)
        safe_top_k = self._normalize_top_k(top_k)
        if method == "hnsw":
            result = self._run_hnsw_query(query_id=query_id, top_k=safe_top_k)
        else:
            result = self._run_retrieval(
                method=method,
                query_id=query_id,
                top_k=safe_top_k,
            )
        result["method_label"] = static_demo.METHOD_LABELS.get(method, method)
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

    def _run_retrieval(
        self,
        *,
        method: str,
        query_id: str,
        top_k: int,
    ) -> dict[str, Any]:
        output_dir = self.runtime_output_root / method
        output_dir.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_retrieval.py"),
            "--method",
            method,
            "--query-id",
            query_id,
            "--top-k",
            str(top_k),
            "--vector-store-dir",
            str(self.vector_store_dir),
            "--output-dir",
            str(output_dir),
        ]

        if method == "bm25":
            method_params = self.method_defaults.get("bm25", {})
            command.extend(
                [
                    "--bm25-k1",
                    str(method_params.get("k1", 1.5)),
                    "--bm25-b",
                    str(method_params.get("b", 0.75)),
                ]
            )
        elif method == "hnsw":
            method_params = self.method_defaults["hnsw"]
            command.extend(
                [
                    "--M",
                    str(method_params.get("M", 16)),
                    "--ef-construction",
                    str(method_params.get("ef_construction", 200)),
                    "--ef-search",
                    str(method_params.get("ef_search", 50)),
                ]
            )
        elif method == "hybrid":
            bm25_params = self.method_defaults.get("bm25", {})
            hnsw_params = self.method_defaults.get("hnsw", {})
            hybrid_params = self.method_defaults.get("hybrid", {})
            command.extend(
                [
                    "--bm25-k1",
                    str(bm25_params.get("k1", 1.5)),
                    "--bm25-b",
                    str(bm25_params.get("b", 0.75)),
                    "--M",
                    str(hnsw_params.get("M", 16)),
                    "--ef-construction",
                    str(hnsw_params.get("ef_construction", 200)),
                    "--ef-search",
                    str(hnsw_params.get("ef_search", 200)),
                    "--hybrid-bm25-top-k",
                    str(hybrid_params.get("bm25_top_k", 20)),
                    "--hybrid-hnsw-top-k",
                    str(hybrid_params.get("hnsw_top_k", 20)),
                    "--hybrid-rrf-k",
                    str(hybrid_params.get("rrf_k", 20)),
                    "--hybrid-bm25-weight",
                    str(hybrid_params.get("bm25_weight", 1.0)),
                    "--hybrid-hnsw-weight",
                    str(hybrid_params.get("hnsw_weight", 2.0)),
                    "--hybrid-hnsw-anchor-k",
                    str(hybrid_params.get("hnsw_anchor_k", 4)),
                ]
            )
        elif method == "single_layer_ann":
            method_params = self.method_defaults["single_layer_ann"]
            command.extend(
                [
                    "--max-degree",
                    str(method_params.get("max_degree", 8)),
                    "--build-ef",
                    str(method_params.get("build_ef", 32)),
                    "--search-ef",
                    str(method_params.get("search_ef", 32)),
                    "--warmup-bruteforce",
                    str(method_params.get("warmup_bruteforce", 128)),
                    "--build-progress-interval",
                    str(method_params.get("build_progress_interval", 10000)),
                ]
            )

        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            env=self._build_subprocess_env(),
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "未知错误"
            raise RuntimeError(f"实时检索失败: {detail}")

        stdout = result.stdout.strip()
        if not stdout:
            raise RuntimeError("实时检索未返回结果")
        return json.loads(stdout)

    def _build_subprocess_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        return env

    def _ensure_hnsw_retriever(self) -> HNSWRetriever:
        with self.hnsw_lock:
            if self.hnsw_retriever is not None and self.hnsw_ready:
                return self.hnsw_retriever

            method_params = self.method_defaults["hnsw"]
            retriever = HNSWRetriever.load(
                corpus_embeddings_path=self.vector_store_dir / "corpus_embeddings.npy",
                corpus_metadata_path=self.vector_store_dir / "corpus_metadata.jsonl",
                query_embeddings_path=self.vector_store_dir / "query_embeddings.npy",
                query_metadata_path=self.vector_store_dir / "query_metadata.jsonl",
                space="cosine",
            )
            retriever.build(
                M=int(method_params.get("M", 16)),
                ef_construction=int(method_params.get("ef_construction", 200)),
            )
            self.hnsw_retriever = retriever
            self.hnsw_ready = True
            return retriever

    def _run_hnsw_query(self, *, query_id: str, top_k: int) -> dict[str, Any]:
        retriever = self._ensure_hnsw_retriever()
        method_params = self.method_defaults["hnsw"]
        result = retriever.search_by_query_id(
            query_id=query_id,
            top_k=top_k,
            ef_search=int(method_params.get("ef_search", 50)),
        )
        return asdict(result)


def build_handler(store: Step14LiveDemoStore):
    class DemoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._write_html(static_demo.INDEX_HTML)
                return
            if parsed.path == "/api/config":
                self._write_json(store.build_config_payload())
                return
            if parsed.path == "/api/search":
                try:
                    params = parse_qs(parsed.query)
                    method = static_demo._require_param(params, "method")
                    query_id = static_demo._require_param(params, "query_id")
                    top_k = int(static_demo._require_param(params, "top_k"))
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
                    query_id = static_demo._require_param(params, "query_id")
                    top_k = int(static_demo._require_param(params, "top_k"))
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


def main() -> None:
    args = parse_args()
    store = Step14LiveDemoStore(
        formal_result_dir=args.formal_result_dir,
        algorithm_result_dir=args.algorithm_result_dir,
        query_metadata_path=args.query_metadata,
        vector_manifest_path=args.vector_manifest,
        runtime_output_root=args.runtime_output_root,
        prebuild_hnsw=not args.check and not args.skip_prebuild_hnsw,
    )

    if args.check:
        payload = store.build_config_payload()
        print(
            json.dumps(
                {
                    "mode": "live",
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
    print(f"[step14-demo-live] http://{args.host}:{args.port}")
    print("[step14-demo-live] 按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[step14-demo-live] 服务已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
