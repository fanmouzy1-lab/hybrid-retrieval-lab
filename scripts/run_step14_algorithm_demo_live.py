from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import run_step14_demo as static_demo
import run_step14_demo_live as system_live


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_OUTPUT_ROOT = (
    ROOT
    / "data"
    / "processed"
    / "medical_retrieval"
    / "step14_algorithm_demo_live"
)


class AlgorithmStep14LiveDemoStore(system_live.Step14LiveDemoStore):
    def __init__(
        self,
        *,
        algorithm_result_dir: Path,
        query_metadata_path: Path,
        vector_manifest_path: Path,
        runtime_output_root: Path,
    ) -> None:
        super().__init__(
            formal_result_dir=algorithm_result_dir,
            algorithm_result_dir=algorithm_result_dir,
            query_metadata_path=query_metadata_path,
            vector_manifest_path=vector_manifest_path,
            runtime_output_root=runtime_output_root,
            prebuild_hnsw=False,
        )

    def _load_config(self) -> dict[str, Any]:
        config_path = self.algorithm_result_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"未找到算法线实验配置文件: {config_path}")

        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
        query_ids = [str(item) for item in raw_config.get("base_query_ids", [])]
        if not query_ids:
            raise ValueError(f"算法线实验配置缺少 base_query_ids: {config_path}")

        return {
            "methods": ["brute_force", "single_layer_ann", "hnsw"],
            "top_k": int(raw_config.get("top_k", 10)),
            "query_ids": query_ids,
            "brute_force": {},
            "single_layer_ann": dict(raw_config.get("single_layer_ann_default", {})),
            "hnsw": dict(raw_config.get("hnsw_default", {})),
        }

    def build_config_payload(self) -> dict[str, Any]:
        payload = super().build_config_payload()
        payload["title"] = "向量检索算法层实时展示"
        payload["subtitle"] = "算法层独立页：brute-force / 单层图 ANN / HNSW"
        payload["default_method"] = "hnsw"
        payload["formal_result_note"] = "实时调用"
        return payload

    def get_single_result(self, *, method: str, query_id: str, top_k: int) -> dict[str, Any]:
        self._validate_method(method)
        self._validate_query_id(query_id)
        safe_top_k = self._normalize_top_k(top_k)
        result = self._run_retrieval(
            method=method,
            query_id=query_id,
            top_k=safe_top_k,
        )
        result["method_label"] = static_demo.METHOD_LABELS.get(method, method)
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="第 14 步算法层展示本地服务（实时检索版）。")
    parser.add_argument(
        "--algorithm-result-dir",
        type=Path,
        default=static_demo.DEFAULT_ALGORITHM_RESULT_DIR,
        help="正式算法线实验结果目录；默认取最新的 formal_algorithm 结果目录",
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
        "--runtime-output-root",
        type=Path,
        default=DEFAULT_RUNTIME_OUTPUT_ROOT,
        help="算法层实时检索结果输出目录",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="本地服务监听地址",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8785,
        help="本地服务端口",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只检查展示数据是否可加载，不启动服务",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = AlgorithmStep14LiveDemoStore(
        algorithm_result_dir=args.algorithm_result_dir,
        query_metadata_path=args.query_metadata,
        vector_manifest_path=args.vector_manifest,
        runtime_output_root=args.runtime_output_root,
    )

    if args.check:
        payload = store.build_config_payload()
        print(
            json.dumps(
                {
                    "mode": "algorithm-live",
                    "algorithm_result_dir": str(args.algorithm_result_dir),
                    "query_count": len(payload["queries"]),
                    "methods": [item["method"] for item in payload["methods"]],
                    "top_k_options": payload["top_k_options"],
                    "default_method": payload["default_method"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    handler = system_live.build_handler(store)
    server = system_live.ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[step14-algorithm-demo-live] http://{args.host}:{args.port}")
    print("[step14-algorithm-demo-live] 按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[step14-algorithm-demo-live] 服务已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
