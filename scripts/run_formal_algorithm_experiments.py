from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hnsw_retrieval.embedding import load_jsonl_records
from hnsw_retrieval.hnsw_search import run_hnsw_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行第 13 步正式算法层实验。")
    parser.add_argument("--query-limit", type=int, default=20, help="每类实验参与评测的 query 数量")
    parser.add_argument("--top-k", type=int, default=10, help="每次检索返回的最大 top-k")
    parser.add_argument(
        "--vector-store-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "vector_store",
        help="正式向量库目录",
    )
    parser.add_argument(
        "--qrels-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "qrels.jsonl",
        help="正式 qrels 文件路径",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments" / "formal_algorithm",
        help="第 13 步实验输出根目录",
    )
    parser.add_argument(
        "--subset-root",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "scale_subsets",
        help="数据规模子集缓存目录",
    )
    parser.add_argument("--ef-search-values", nargs="+", type=int, default=[10, 20, 50, 100, 200], help="HNSW efSearch 扫描列表")
    parser.add_argument("--M-values", nargs="+", type=int, default=[8, 12, 16, 24], help="HNSW M 扫描列表")
    parser.add_argument("--ef-construction-values", nargs="+", type=int, default=[100, 200, 400], help="HNSW efConstruction 扫描列表")
    parser.add_argument("--scale-values", nargs="+", type=int, default=[5000, 20000, 50000, 114292], help="数据规模扫描列表，对应语料 chunk 数")
    parser.add_argument("--M", type=int, default=16, help="三方法对比和其余实验的默认 HNSW M")
    parser.add_argument("--ef-construction", type=int, default=200, help="三方法对比和其余实验的默认 HNSW efConstruction")
    parser.add_argument("--ef-search", type=int, default=200, help="三方法对比和其余实验的默认 HNSW efSearch")
    parser.add_argument("--max-degree", type=int, default=8, help="单层图 ANN 最大邻接度")
    parser.add_argument("--build-ef", type=int, default=32, help="单层图 ANN 建图扩展宽度")
    parser.add_argument("--search-ef", type=int, default=32, help="单层图 ANN 查询扩展宽度")
    parser.add_argument("--warmup-bruteforce", type=int, default=128, help="单层图 ANN 建图初期暴力邻居数")
    parser.add_argument("--build-progress-interval", type=int, default=10000, help="单层图 ANN 建图进度打印间隔")
    parser.add_argument("--skip-method-comparison", action="store_true", help="跳过三方法对比实验")
    parser.add_argument("--skip-ef-search", action="store_true", help="跳过 efSearch 扫描实验")
    parser.add_argument("--skip-M", action="store_true", help="跳过 M 扫描实验")
    parser.add_argument("--skip-ef-construction", action="store_true", help="跳过 efConstruction 扫描实验")
    parser.add_argument("--skip-scale", action="store_true", help="跳过数据规模扫描实验")
    return parser.parse_args()


def build_hnsw_config(args: argparse.Namespace) -> dict[str, int]:
    return {
        "M": args.M,
        "ef_construction": args.ef_construction,
        "ef_search": args.ef_search,
    }


def build_single_ann_config(args: argparse.Namespace) -> dict[str, int]:
    return {
        "max_degree": args.max_degree,
        "build_ef": args.build_ef,
        "search_ef": args.search_ef,
        "warmup_bruteforce": args.warmup_bruteforce,
        "build_progress_interval": args.build_progress_interval,
    }


def load_qrels_entries(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    seen_queries: set[str] = set()
    for item in load_jsonl_records(path):
        query_id = str(item["query_id"])
        if query_id in seen_queries:
            continue
        seen_queries.add(query_id)
        entries.append((query_id, str(item["doc_id"])))
    return entries


def select_query_ids(
    qrels_entries: list[tuple[str, str]],
    query_limit: int,
) -> tuple[list[str], dict[str, str]]:
    query_ids: list[str] = []
    relevant_map: dict[str, str] = {}
    for query_id, doc_id in qrels_entries:
        if query_id in relevant_map:
            continue
        query_ids.append(query_id)
        relevant_map[query_id] = doc_id
        if len(query_ids) >= query_limit:
            break
    return query_ids, relevant_map


def get_corpus_size(vector_store_dir: Path) -> int:
    corpus_embeddings = np.load(vector_store_dir / "corpus_embeddings.npy", mmap_mode="r")
    return int(corpus_embeddings.shape[0])


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def create_scale_subset(
    *,
    source_vector_store_dir: Path,
    subset_root: Path,
    corpus_size: int,
    qrels_entries: list[tuple[str, str]],
    query_limit: int,
) -> tuple[Path, list[str], dict[str, str]]:
    subset_dir = subset_root / f"corpus_{corpus_size}"
    manifest_path = subset_dir / "subset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return (
            subset_dir,
            [str(item) for item in manifest["query_ids"]],
            {str(k): str(v) for k, v in manifest["relevant_map"].items()},
        )

    subset_dir.mkdir(parents=True, exist_ok=True)
    corpus_metadata = load_jsonl_records(source_vector_store_dir / "corpus_metadata.jsonl")
    doc_to_indices: dict[str, list[int]] = {}
    for index, record in enumerate(corpus_metadata):
        doc_id = str(record["doc_id"])
        doc_to_indices.setdefault(doc_id, []).append(index)

    query_ids: list[str] = []
    relevant_map: dict[str, str] = {}
    selected_indices: set[int] = set()
    for query_id, doc_id in qrels_entries:
        if len(query_ids) >= query_limit:
            break
        if query_id in relevant_map:
            continue
        indices = doc_to_indices.get(doc_id, [])
        if not indices:
            continue
        query_ids.append(query_id)
        relevant_map[query_id] = doc_id
        selected_indices.update(indices)

    if len(selected_indices) > corpus_size:
        raise RuntimeError(
            f"所选相关文档 chunk 数 {len(selected_indices)} 超过目标规模 {corpus_size}"
        )

    for index in range(len(corpus_metadata)):
        if len(selected_indices) >= corpus_size:
            break
        selected_indices.add(index)

    sorted_indices = sorted(selected_indices)
    source_embeddings = np.load(
        source_vector_store_dir / "corpus_embeddings.npy",
        mmap_mode="r",
    )
    subset_embeddings = np.asarray(source_embeddings[sorted_indices], dtype=np.float32)
    np.save(subset_dir / "corpus_embeddings.npy", subset_embeddings)

    with (subset_dir / "corpus_metadata.jsonl").open("w", encoding="utf-8") as file:
        for new_row_id, old_index in enumerate(sorted_indices):
            item = dict(corpus_metadata[old_index])
            item["vector_row_id"] = new_row_id
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    shutil.copy2(
        source_vector_store_dir / "query_embeddings.npy",
        subset_dir / "query_embeddings.npy",
    )
    shutil.copy2(
        source_vector_store_dir / "query_metadata.jsonl",
        subset_dir / "query_metadata.jsonl",
    )

    manifest = {
        "corpus_size": corpus_size,
        "query_ids": query_ids,
        "relevant_map": relevant_map,
        "source_vector_store_dir": str(source_vector_store_dir),
    }
    write_json(manifest_path, manifest)
    return subset_dir, query_ids, relevant_map


def write_query_id_file(path: Path, query_ids: list[str]) -> None:
    path.write_text("\n".join(query_ids) + "\n", encoding="utf-8")


def run_cpp_batch_method(
    *,
    method: str,
    query_ids: list[str],
    top_k: int,
    vector_store_dir: Path,
    output_dir: Path,
    single_ann_config: dict[str, int],
) -> None:
    if method == "brute_force":
        executable = ROOT / "bin" / f"bruteforce_search{EXE_SUFFIX}"
    elif method == "single_layer_ann":
        executable = ROOT / "bin" / f"single_layer_ann{EXE_SUFFIX}"
    else:
        raise ValueError(f"不支持的 C++ 方法: {method}")

    if not executable.exists():
        raise FileNotFoundError(f"未找到可执行文件: {executable}")

    query_id_file = output_dir / "query_ids.txt"
    write_query_id_file(query_id_file, query_ids)

    command = [
        str(executable),
        "--corpus-embeddings",
        str(vector_store_dir / "corpus_embeddings.npy"),
        "--corpus-metadata",
        str(vector_store_dir / "corpus_metadata.jsonl"),
        "--query-embeddings",
        str(vector_store_dir / "query_embeddings.npy"),
        "--query-metadata",
        str(vector_store_dir / "query_metadata.jsonl"),
        "--output-dir",
        str(output_dir),
        "--query-id-file",
        str(query_id_file),
        "--top-k",
        str(top_k),
    ]
    if method == "single_layer_ann":
        command.extend(
            [
                "--max-degree",
                str(single_ann_config["max_degree"]),
                "--build-ef",
                str(single_ann_config["build_ef"]),
                "--search-ef",
                str(single_ann_config["search_ef"]),
                "--warmup-bruteforce",
                str(single_ann_config["warmup_bruteforce"]),
                "--build-progress-interval",
                str(single_ann_config["build_progress_interval"]),
            ]
        )

    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def collect_method_results(
    *,
    method: str,
    query_ids: list[str],
    top_k: int,
    relevant_map: dict[str, str],
    method_dir: Path,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for query_id in query_ids:
        result_file = method_dir / f"query_{query_id}_top{top_k}.json"
        payload = json.loads(result_file.read_text(encoding="utf-8"))
        items.append(
            {
                "method": method,
                "query_id": query_id,
                "relevant_doc_id": relevant_map[query_id],
                "result_file": str(result_file),
                "result": payload,
            }
        )
    return items


def write_raw_jsonl(path: Path, all_results: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for item in all_results:
            payload = {
                "method": item["method"],
                "query_id": item["query_id"],
                "relevant_doc_id": item["relevant_doc_id"],
                "result_file": item["result_file"],
                "build_seconds": item["result"]["build_seconds"],
                "query_seconds": item["result"]["query_seconds"],
            }
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_per_query_rows(all_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in all_results:
        result = item["result"]
        doc_ids = [str(hit["doc_id"]) for hit in result["hits"]]
        relevant_doc_id = str(item["relevant_doc_id"])
        rows.append(
            {
                "method": item["method"],
                "query_id": item["query_id"],
                "relevant_doc_id": relevant_doc_id,
                "top1_hit": int(relevant_doc_id in doc_ids[:1]),
                "top5_hit": int(relevant_doc_id in doc_ids[:5]),
                "top10_hit": int(relevant_doc_id in doc_ids[:10]),
                "build_seconds": float(result["build_seconds"]),
                "query_seconds": float(result["query_seconds"]),
                "hit_count": int(result["hit_count"]),
            }
        )
    return rows


def build_summary_rows(per_query_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({row["method"] for row in per_query_rows})
    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        rows = [row for row in per_query_rows if row["method"] == method]
        summary_rows.append(
            {
                "method": method,
                "query_count": len(rows),
                "avg_build_seconds": round(statistics.mean(row["build_seconds"] for row in rows), 6),
                "avg_query_seconds": round(statistics.mean(row["query_seconds"] for row in rows), 6),
                "recall_at_1": round(statistics.mean(row["top1_hit"] for row in rows), 4),
                "recall_at_5": round(statistics.mean(row["top5_hit"] for row in rows), 4),
                "recall_at_10": round(statistics.mean(row["top10_hit"] for row in rows), 4),
            }
        )
    return summary_rows


def write_summary_markdown(
    path: Path,
    experiment_name: str,
    summary_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    lines = [
        f"# {experiment_name}",
        "",
        "## 实验配置",
        "",
        f"- query_ids：`{', '.join(config['query_ids'])}`",
        f"- top-k：`{config['top_k']}`",
        f"- methods：`{', '.join(config['methods'])}`",
        f"- vector_store_dir：`{config['vector_store_dir']}`",
        "",
        "## 汇总表",
        "",
        "| method | query_count | avg_build_seconds | avg_query_seconds | recall@1 | recall@5 | recall@10 | index_size_mb |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['query_count']} | {row['avg_build_seconds']:.6f} | "
            f"{row['avg_query_seconds']:.6f} | {row['recall_at_1']:.4f} | "
            f"{row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} | "
            f"{row.get('index_size_mb', '')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sweep_markdown(
    path: Path,
    *,
    title: str,
    rows: list[dict[str, Any]],
    x_key: str,
    x_label: str,
) -> None:
    lines = [
        f"# {title}",
        "",
        f"| {x_label} | avg_build_seconds | avg_query_seconds | recall@1 | recall@5 | recall@10 | index_size_mb |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row[x_key]} | {row['avg_build_seconds']:.6f} | {row['avg_query_seconds']:.6f} | "
            f"{row['recall_at_1']:.4f} | {row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} | "
            f"{row.get('index_size_mb', '')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_scale_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    methods = sorted({row["method"] for row in rows})
    lines = [
        "# 数据规模扫描实验汇总",
        "",
    ]
    for method in methods:
        lines.append(f"## {method}")
        lines.append("")
        lines.append("| corpus_size | avg_build_seconds | avg_query_seconds | recall@1 | recall@5 | recall@10 |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        method_rows = [row for row in rows if row["method"] == method]
        method_rows.sort(key=lambda item: int(item["corpus_size"]))
        for row in method_rows:
            lines.append(
                f"| {row['corpus_size']} | {row['avg_build_seconds']:.6f} | "
                f"{row['avg_query_seconds']:.6f} | {row['recall_at_1']:.4f} | "
                f"{row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bar_chart_svg(
    path: Path,
    *,
    title: str,
    rows: list[dict[str, Any]],
    value_key: str,
    label_key: str,
    value_format: str,
) -> None:
    width = 720
    height = 420
    margin_left = 80
    margin_right = 40
    margin_top = 50
    margin_bottom = 70
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    values = [float(row[value_key]) for row in rows]
    labels = [str(row[label_key]) for row in rows]
    max_value = max(values) if values else 1.0
    if max_value <= 0:
        max_value = 1.0

    bar_width = chart_width / max(1, len(rows)) * 0.6
    gap = chart_width / max(1, len(rows))
    colors = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="20" fill="#222">{title}</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#444"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#444"/>',
    ]

    for idx, (label, value) in enumerate(zip(labels, values)):
        x = margin_left + idx * gap + (gap - bar_width) / 2
        bar_height = chart_height * (value / max_value)
        y = height - margin_bottom - bar_height
        color = colors[idx % len(colors)]
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12" fill="#222">{value_format.format(value)}</text>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{height - margin_bottom + 22}" text-anchor="middle" font-size="12" fill="#222">{label}</text>')

    path.write_text("\n".join(parts + ["</svg>"]) + "\n", encoding="utf-8")


def write_grouped_recall_svg(path: Path, *, title: str, rows: list[dict[str, Any]]) -> None:
    width = 760
    height = 440
    margin_left = 80
    margin_right = 40
    margin_top = 50
    margin_bottom = 70
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    metrics = ["recall_at_1", "recall_at_5", "recall_at_10"]
    metric_labels = ["R@1", "R@5", "R@10"]
    colors = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b"]

    group_gap = chart_width / max(1, len(metrics))
    bar_width = group_gap / max(2, len(rows) + 1) * 0.7

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="20" fill="#222">{title}</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#444"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#444"/>',
    ]

    for group_idx, metric in enumerate(metrics):
        group_x = margin_left + group_idx * group_gap
        parts.append(f'<text x="{group_x + group_gap / 2:.1f}" y="{height - margin_bottom + 24}" text-anchor="middle" font-size="12" fill="#222">{metric_labels[group_idx]}</text>')
        for method_idx, row in enumerate(rows):
            value = float(row[metric])
            x = group_x + 20 + method_idx * (bar_width + 10)
            bar_height = chart_height * value
            y = height - margin_bottom - bar_height
            color = colors[method_idx % len(colors)]
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="11" fill="#222">{value:.3f}</text>')

    legend_y = margin_top
    for idx, row in enumerate(rows):
        x = width - margin_right - 140
        y = legend_y + idx * 20
        color = colors[idx % len(colors)]
        parts.append(f'<rect x="{x}" y="{y}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{x + 18}" y="{y + 11}" font-size="12" fill="#222">{row["method"]}</text>')

    path.write_text("\n".join(parts + ["</svg>"]) + "\n", encoding="utf-8")


def write_line_chart_svg(
    path: Path,
    *,
    title: str,
    x_labels: list[str],
    series: list[dict[str, Any]],
    value_format: str,
) -> None:
    width = 760
    height = 440
    margin_left = 80
    margin_right = 40
    margin_top = 50
    margin_bottom = 70
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom

    all_values = [float(value) for item in series for value in item["values"]]
    max_value = max(all_values) if all_values else 1.0
    if max_value <= 0:
        max_value = 1.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="20" fill="#222">{title}</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - margin_right}" y2="{height - margin_bottom}" stroke="#444"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#444"/>',
    ]

    point_gap = chart_width / max(1, len(x_labels) - 1) if len(x_labels) > 1 else 0
    for idx, label in enumerate(x_labels):
        x = margin_left + idx * point_gap
        parts.append(f'<text x="{x:.1f}" y="{height - margin_bottom + 24}" text-anchor="middle" font-size="12" fill="#222">{label}</text>')

    for item in series:
        color = item["color"]
        points: list[str] = []
        for idx, value in enumerate(item["values"]):
            x = margin_left + idx * point_gap
            y = height - margin_bottom - chart_height * (float(value) / max_value)
            points.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(points)}"/>')
        for idx, value in enumerate(item["values"]):
            x = margin_left + idx * point_gap
            y = height - margin_bottom - chart_height * (float(value) / max_value)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            parts.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="11" fill="#222">{value_format.format(float(value))}</text>')

    legend_x = width - margin_right - 170
    legend_y = margin_top
    for idx, item in enumerate(series):
        y = legend_y + idx * 20
        parts.append(f'<line x1="{legend_x}" y1="{y + 6}" x2="{legend_x + 16}" y2="{y + 6}" stroke="{item["color"]}" stroke-width="2.5"/>')
        parts.append(f'<text x="{legend_x + 24}" y="{y + 10}" font-size="12" fill="#222">{item["label"]}</text>')

    path.write_text("\n".join(parts + ["</svg>"]) + "\n", encoding="utf-8")


def write_multi_series_chart_for_scale(
    path: Path,
    *,
    title: str,
    rows: list[dict[str, Any]],
    value_key: str,
    value_format: str,
) -> None:
    methods = sorted({row["method"] for row in rows})
    colors = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b"]
    scale_values = sorted({int(row["corpus_size"]) for row in rows})
    x_labels = [str(value) for value in scale_values]

    series: list[dict[str, Any]] = []
    for index, method in enumerate(methods):
        method_rows = [row for row in rows if row["method"] == method]
        method_rows.sort(key=lambda item: int(item["corpus_size"]))
        series.append(
            {
                "label": method,
                "values": [float(row[value_key]) for row in method_rows],
                "color": colors[index % len(colors)],
            }
        )

    write_line_chart_svg(
        path,
        title=title,
        x_labels=x_labels,
        series=series,
        value_format=value_format,
    )


def run_batch_experiment(
    *,
    run_dir: Path,
    experiment_name: str,
    methods: list[str],
    query_ids: list[str],
    relevant_map: dict[str, str],
    vector_store_dir: Path,
    top_k: int,
    hnsw_config: dict[str, int],
    single_ann_config: dict[str, int],
    save_hnsw_index: bool,
    extra_config: dict[str, Any],
) -> list[dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_root = run_dir / "raw_results"
    raw_root.mkdir(parents=True, exist_ok=True)

    config = {
        "experiment_name": experiment_name,
        "methods": methods,
        "query_ids": query_ids,
        "vector_store_dir": str(vector_store_dir),
        "top_k": top_k,
        "hnsw": hnsw_config,
        "single_layer_ann": single_ann_config,
    }
    config.update(extra_config)
    write_json(run_dir / "config.json", config)

    print(f"[step13] 开始实验: {experiment_name}")
    all_results: list[dict[str, Any]] = []
    index_size_map: dict[str, float] = {}

    for method in methods:
        print(f"[step13] 运行方法: {method}")
        method_dir = raw_root / method
        method_dir.mkdir(parents=True, exist_ok=True)

        if method == "hnsw":
            batch_payload = run_hnsw_batch(
                corpus_embeddings_path=vector_store_dir / "corpus_embeddings.npy",
                corpus_metadata_path=vector_store_dir / "corpus_metadata.jsonl",
                query_embeddings_path=vector_store_dir / "query_embeddings.npy",
                query_metadata_path=vector_store_dir / "query_metadata.jsonl",
                query_ids=query_ids,
                top_k=top_k,
                M=hnsw_config["M"],
                ef_construction=hnsw_config["ef_construction"],
                ef_search=hnsw_config["ef_search"],
                output_dir=method_dir,
                save_index=save_hnsw_index,
            )
            if "index_file" in batch_payload:
                index_path = Path(batch_payload["index_file"])
                if index_path.exists():
                    index_size_map[method] = round(index_path.stat().st_size / (1024 * 1024), 6)
        elif method in {"brute_force", "single_layer_ann"}:
            run_cpp_batch_method(
                method=method,
                query_ids=query_ids,
                top_k=top_k,
                vector_store_dir=vector_store_dir,
                output_dir=method_dir,
                single_ann_config=single_ann_config,
            )
        else:
            raise ValueError(f"不支持的方法: {method}")

        all_results.extend(
            collect_method_results(
                method=method,
                query_ids=query_ids,
                top_k=top_k,
                relevant_map=relevant_map,
                method_dir=method_dir,
            )
        )

        if method == "hnsw" and save_hnsw_index:
            index_path = method_dir / f"hnsw_index_M{hnsw_config['M']}_efC{hnsw_config['ef_construction']}.bin"
            if index_path.exists():
                index_size_map[method] = round(index_path.stat().st_size / (1024 * 1024), 6)

    write_raw_jsonl(run_dir / "all_results.jsonl", all_results)
    per_query_rows = build_per_query_rows(all_results)
    summary_rows = build_summary_rows(per_query_rows)
    for row in summary_rows:
        if row["method"] in index_size_map:
            row["index_size_mb"] = index_size_map[row["method"]]

    write_csv(run_dir / "per_query_results.csv", per_query_rows)
    write_csv(run_dir / "summary.csv", summary_rows)
    write_summary_markdown(run_dir / "summary.md", experiment_name, summary_rows, config)
    if len(summary_rows) > 1:
        write_bar_chart_svg(
            run_dir / "avg_query_time.svg",
            title="Average Query Time",
            rows=summary_rows,
            value_key="avg_query_seconds",
            label_key="method",
            value_format="{:.6f}s",
        )
        write_grouped_recall_svg(
            run_dir / "recall_at_k.svg",
            title="Recall@K",
            rows=summary_rows,
        )
    return summary_rows


def main() -> None:
    args = parse_args()

    qrels_entries = load_qrels_entries(args.qrels_path)
    base_query_ids, base_relevant_map = select_query_ids(qrels_entries, args.query_limit)

    run_name = datetime.now().strftime("step13_run_%Y%m%d_%H%M%S")
    run_root = args.output_root / run_name
    run_root.mkdir(parents=True, exist_ok=True)

    root_config = {
        "query_limit": args.query_limit,
        "top_k": args.top_k,
        "vector_store_dir": str(args.vector_store_dir),
        "qrels_path": str(args.qrels_path),
        "subset_root": str(args.subset_root),
        "base_query_ids": base_query_ids,
        "hnsw_default": build_hnsw_config(args),
        "single_layer_ann_default": build_single_ann_config(args),
        "ef_search_values": args.ef_search_values,
        "M_values": args.M_values,
        "ef_construction_values": args.ef_construction_values,
        "scale_values": args.scale_values,
    }
    write_json(run_root / "config.json", root_config)

    overview_lines = [
        "# 第 13 步算法层实验",
        "",
        f"- query 数量：`{args.query_limit}`",
        f"- top-k：`{args.top_k}`",
        f"- 基础 query 集：`{', '.join(base_query_ids)}`",
        "",
    ]

    if not args.skip_method_comparison:
        comparison_dir = run_root / "01_method_comparison"
        run_batch_experiment(
            run_dir=comparison_dir,
            experiment_name="三方法对比实验",
            methods=["brute_force", "single_layer_ann", "hnsw"],
            query_ids=base_query_ids,
            relevant_map=base_relevant_map,
            vector_store_dir=args.vector_store_dir,
            top_k=args.top_k,
            hnsw_config=build_hnsw_config(args),
            single_ann_config=build_single_ann_config(args),
            save_hnsw_index=False,
            extra_config={"type": "method_comparison"},
        )
        overview_lines.append(f"- 三方法对比：[{comparison_dir.name}]({comparison_dir.as_posix()})")

    if not args.skip_ef_search:
        ef_root = run_root / "02_ef_search_sweep"
        ef_root.mkdir(parents=True, exist_ok=True)
        ef_rows: list[dict[str, Any]] = []
        for ef_search in args.ef_search_values:
            batch_dir = ef_root / f"ef_search_{ef_search}"
            summary_rows = run_batch_experiment(
                run_dir=batch_dir,
                experiment_name=f"HNSW efSearch={ef_search}",
                methods=["hnsw"],
                query_ids=base_query_ids,
                relevant_map=base_relevant_map,
                vector_store_dir=args.vector_store_dir,
                top_k=args.top_k,
                hnsw_config={"M": args.M, "ef_construction": args.ef_construction, "ef_search": ef_search},
                single_ann_config=build_single_ann_config(args),
                save_hnsw_index=False,
                extra_config={"type": "ef_search_sweep", "ef_search": ef_search},
            )
            row = dict(summary_rows[0])
            row["ef_search"] = ef_search
            ef_rows.append(row)
        write_csv(ef_root / "sweep_summary.csv", ef_rows)
        write_sweep_markdown(ef_root / "sweep_summary.md", title="efSearch 扫描实验汇总", rows=ef_rows, x_key="ef_search", x_label="ef_search")
        write_line_chart_svg(
            ef_root / "ef_search_query_time.svg",
            title="efSearch vs Average Query Time",
            x_labels=[str(row["ef_search"]) for row in ef_rows],
            series=[{"label": "avg_query_seconds", "values": [float(row["avg_query_seconds"]) for row in ef_rows], "color": "#4e79a7"}],
            value_format="{:.6f}",
        )
        write_line_chart_svg(
            ef_root / "ef_search_recall_at10.svg",
            title="efSearch vs Recall@10",
            x_labels=[str(row["ef_search"]) for row in ef_rows],
            series=[{"label": "recall@10", "values": [float(row["recall_at_10"]) for row in ef_rows], "color": "#e15759"}],
            value_format="{:.4f}",
        )
        overview_lines.append(f"- efSearch 扫描：[{ef_root.name}]({ef_root.as_posix()})")

    if not args.skip_M:
        m_root = run_root / "03_M_sweep"
        m_root.mkdir(parents=True, exist_ok=True)
        m_rows: list[dict[str, Any]] = []
        for value in args.M_values:
            batch_dir = m_root / f"M_{value}"
            summary_rows = run_batch_experiment(
                run_dir=batch_dir,
                experiment_name=f"HNSW M={value}",
                methods=["hnsw"],
                query_ids=base_query_ids,
                relevant_map=base_relevant_map,
                vector_store_dir=args.vector_store_dir,
                top_k=args.top_k,
                hnsw_config={"M": value, "ef_construction": args.ef_construction, "ef_search": args.ef_search},
                single_ann_config=build_single_ann_config(args),
                save_hnsw_index=True,
                extra_config={"type": "M_sweep", "M": value},
            )
            row = dict(summary_rows[0])
            row["M"] = value
            m_rows.append(row)
        write_csv(m_root / "sweep_summary.csv", m_rows)
        write_sweep_markdown(m_root / "sweep_summary.md", title="M 扫描实验汇总", rows=m_rows, x_key="M", x_label="M")
        write_line_chart_svg(
            m_root / "M_query_time.svg",
            title="M vs Average Query Time",
            x_labels=[str(row["M"]) for row in m_rows],
            series=[{"label": "avg_query_seconds", "values": [float(row["avg_query_seconds"]) for row in m_rows], "color": "#4e79a7"}],
            value_format="{:.6f}",
        )
        write_line_chart_svg(
            m_root / "M_recall_at10.svg",
            title="M vs Recall@10",
            x_labels=[str(row["M"]) for row in m_rows],
            series=[{"label": "recall@10", "values": [float(row["recall_at_10"]) for row in m_rows], "color": "#e15759"}],
            value_format="{:.4f}",
        )
        write_line_chart_svg(
            m_root / "M_build_time.svg",
            title="M vs Build Time",
            x_labels=[str(row["M"]) for row in m_rows],
            series=[{"label": "avg_build_seconds", "values": [float(row["avg_build_seconds"]) for row in m_rows], "color": "#59a14f"}],
            value_format="{:.4f}",
        )
        if any("index_size_mb" in row for row in m_rows):
            write_line_chart_svg(
                m_root / "M_index_size.svg",
                title="M vs Index Size(MB)",
                x_labels=[str(row["M"]) for row in m_rows],
                series=[{"label": "index_size_mb", "values": [float(row.get("index_size_mb", 0.0)) for row in m_rows], "color": "#f28e2b"}],
                value_format="{:.3f}",
            )
        overview_lines.append(f"- M 扫描：[{m_root.name}]({m_root.as_posix()})")

    if not args.skip_ef_construction:
        efc_root = run_root / "04_ef_construction_sweep"
        efc_root.mkdir(parents=True, exist_ok=True)
        efc_rows: list[dict[str, Any]] = []
        for value in args.ef_construction_values:
            batch_dir = efc_root / f"ef_construction_{value}"
            summary_rows = run_batch_experiment(
                run_dir=batch_dir,
                experiment_name=f"HNSW efConstruction={value}",
                methods=["hnsw"],
                query_ids=base_query_ids,
                relevant_map=base_relevant_map,
                vector_store_dir=args.vector_store_dir,
                top_k=args.top_k,
                hnsw_config={"M": args.M, "ef_construction": value, "ef_search": args.ef_search},
                single_ann_config=build_single_ann_config(args),
                save_hnsw_index=False,
                extra_config={"type": "ef_construction_sweep", "ef_construction": value},
            )
            row = dict(summary_rows[0])
            row["ef_construction"] = value
            efc_rows.append(row)
        write_csv(efc_root / "sweep_summary.csv", efc_rows)
        write_sweep_markdown(efc_root / "sweep_summary.md", title="efConstruction 扫描实验汇总", rows=efc_rows, x_key="ef_construction", x_label="ef_construction")
        write_line_chart_svg(
            efc_root / "ef_construction_build_time.svg",
            title="efConstruction vs Build Time",
            x_labels=[str(row["ef_construction"]) for row in efc_rows],
            series=[{"label": "avg_build_seconds", "values": [float(row["avg_build_seconds"]) for row in efc_rows], "color": "#59a14f"}],
            value_format="{:.4f}",
        )
        write_line_chart_svg(
            efc_root / "ef_construction_query_time.svg",
            title="efConstruction vs Average Query Time",
            x_labels=[str(row["ef_construction"]) for row in efc_rows],
            series=[{"label": "avg_query_seconds", "values": [float(row["avg_query_seconds"]) for row in efc_rows], "color": "#4e79a7"}],
            value_format="{:.6f}",
        )
        write_line_chart_svg(
            efc_root / "ef_construction_recall_at10.svg",
            title="efConstruction vs Recall@10",
            x_labels=[str(row["ef_construction"]) for row in efc_rows],
            series=[{"label": "recall@10", "values": [float(row["recall_at_10"]) for row in efc_rows], "color": "#e15759"}],
            value_format="{:.4f}",
        )
        overview_lines.append(f"- efConstruction 扫描：[{efc_root.name}]({efc_root.as_posix()})")

    if not args.skip_scale:
        scale_root = run_root / "05_data_scale_sweep"
        scale_root.mkdir(parents=True, exist_ok=True)
        scale_rows: list[dict[str, Any]] = []
        full_corpus_size = get_corpus_size(args.vector_store_dir)
        for corpus_size in args.scale_values:
            if corpus_size >= full_corpus_size:
                current_store_dir = args.vector_store_dir
                current_query_ids = base_query_ids
                current_relevant_map = base_relevant_map
            else:
                current_store_dir, current_query_ids, current_relevant_map = create_scale_subset(
                    source_vector_store_dir=args.vector_store_dir,
                    subset_root=args.subset_root,
                    corpus_size=corpus_size,
                    qrels_entries=qrels_entries,
                    query_limit=args.query_limit,
                )
            batch_dir = scale_root / f"corpus_{corpus_size}"
            summary_rows = run_batch_experiment(
                run_dir=batch_dir,
                experiment_name=f"数据规模={corpus_size}",
                methods=["brute_force", "single_layer_ann", "hnsw"],
                query_ids=current_query_ids,
                relevant_map=current_relevant_map,
                vector_store_dir=current_store_dir,
                top_k=args.top_k,
                hnsw_config=build_hnsw_config(args),
                single_ann_config=build_single_ann_config(args),
                save_hnsw_index=False,
                extra_config={"type": "data_scale_sweep", "corpus_size": corpus_size, "vector_store_dir": str(current_store_dir)},
            )
            for row in summary_rows:
                item = dict(row)
                item["corpus_size"] = corpus_size
                scale_rows.append(item)
        write_csv(scale_root / "sweep_summary.csv", scale_rows)
        write_scale_markdown(scale_root / "sweep_summary.md", scale_rows)
        write_multi_series_chart_for_scale(
            scale_root / "scale_query_time.svg",
            title="Corpus Size vs Average Query Time",
            rows=scale_rows,
            value_key="avg_query_seconds",
            value_format="{:.6f}",
        )
        write_multi_series_chart_for_scale(
            scale_root / "scale_recall_at10.svg",
            title="Corpus Size vs Recall@10",
            rows=scale_rows,
            value_key="recall_at_10",
            value_format="{:.4f}",
        )
        overview_lines.append(f"- 数据规模扫描：[{scale_root.name}]({scale_root.as_posix()})")

    (run_root / "README.md").write_text("\n".join(overview_lines) + "\n", encoding="utf-8")
    print(f"[step13] 实验根目录: {run_root}")


if __name__ == "__main__":
    main()
