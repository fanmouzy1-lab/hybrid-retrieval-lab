from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自动运行三种检索方法对比实验。")
    parser.add_argument(
        "--query-limit",
        type=int,
        default=10,
        help="参与实验的 query 数量",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="每次检索返回的最大 top-k",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["brute_force", "single_layer_ann", "hnsw"],
        choices=["brute_force", "single_layer_ann", "hnsw"],
        help="参与实验的方法列表",
    )
    parser.add_argument(
        "--qrels-path",
        type=Path,
        default=ROOT / "data" / "processed" / "medical_retrieval" / "qrels.jsonl",
        help="qrels 文件路径",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments",
        help="实验输出根目录",
    )
    parser.add_argument(
        "--M",
        type=int,
        default=16,
        help="HNSW 参数 M",
    )
    parser.add_argument(
        "--ef-construction",
        type=int,
        default=200,
        help="HNSW 参数 efConstruction",
    )
    parser.add_argument(
        "--ef-search",
        type=int,
        default=50,
        help="HNSW 参数 efSearch",
    )
    parser.add_argument(
        "--max-degree",
        type=int,
        default=8,
        help="单层图 ANN 最大邻接度",
    )
    parser.add_argument(
        "--build-ef",
        type=int,
        default=32,
        help="单层图 ANN 建图扩展宽度",
    )
    parser.add_argument(
        "--search-ef",
        type=int,
        default=32,
        help="单层图 ANN 查询扩展宽度",
    )
    parser.add_argument(
        "--warmup-bruteforce",
        type=int,
        default=128,
        help="单层图 ANN 建图初期的暴力邻居数",
    )
    parser.add_argument(
        "--build-progress-interval",
        type=int,
        default=10000,
        help="单层图 ANN 建图进度打印间隔",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query_ids, qrels = load_query_ids(args.qrels_path, args.query_limit)

    run_name = datetime.now().strftime("algorithm_run_%Y%m%d_%H%M%S")
    run_dir = args.output_root / run_name
    raw_dir = run_dir / "raw_results"
    raw_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "query_limit": args.query_limit,
        "top_k": args.top_k,
        "methods": args.methods,
        "qrels_path": str(args.qrels_path),
        "query_ids": query_ids,
        "hnsw": {
            "M": args.M,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
        },
        "single_layer_ann": {
            "max_degree": args.max_degree,
            "build_ef": args.build_ef,
            "search_ef": args.search_ef,
            "warmup_bruteforce": args.warmup_bruteforce,
            "build_progress_interval": args.build_progress_interval,
        },
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    all_results: list[dict[str, Any]] = []
    for method in args.methods:
        print(f"[experiment] 开始运行方法: {method}")
        method_dir = raw_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        for index, query_id in enumerate(query_ids, start=1):
            print(f"[experiment] {method} query {index}/{len(query_ids)} id={query_id}")
            result = run_single_query(method=method, query_id=query_id, top_k=args.top_k, args=args)
            result_path = method_dir / f"query_{query_id}_top{args.top_k}.json"
            result_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            all_results.append(
                {
                    "method": method,
                    "query_id": query_id,
                    "relevant_doc_id": qrels[query_id],
                    "result_file": str(result_path),
                    "result": result,
                }
            )

    write_raw_jsonl(run_dir / "all_results.jsonl", all_results)
    per_query_rows = build_per_query_rows(all_results)
    summary_rows = build_summary_rows(per_query_rows)

    write_csv(run_dir / "per_query_results.csv", per_query_rows)
    write_csv(run_dir / "summary.csv", summary_rows)
    write_summary_markdown(run_dir / "summary.md", summary_rows, config)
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

    print(f"[experiment] 实验输出目录: {run_dir}")


def load_query_ids(qrels_path: Path, query_limit: int) -> tuple[list[str], dict[str, str]]:
    query_ids: list[str] = []
    qrels: dict[str, str] = {}
    with qrels_path.open("r", encoding="utf-8") as file:
        for line in file:
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            query_id = str(item["query_id"])
            if query_id in qrels:
                continue
            qrels[query_id] = str(item["doc_id"])
            query_ids.append(query_id)
            if len(query_ids) >= query_limit:
                break
    return query_ids, qrels


def run_single_query(method: str, query_id: str, top_k: int, args: argparse.Namespace) -> dict[str, Any]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_retrieval.py"),
        "--method",
        method,
        "--query-id",
        query_id,
        "--top-k",
        str(top_k),
    ]
    if method == "hnsw":
        command.extend(
            [
                "--M",
                str(args.M),
                "--ef-construction",
                str(args.ef_construction),
                "--ef-search",
                str(args.ef_search),
            ]
        )
    elif method == "single_layer_ann":
        command.extend(
            [
                "--max-degree",
                str(args.max_degree),
                "--build-ef",
                str(args.build_ef),
                "--search-ef",
                str(args.search_ef),
                "--warmup-bruteforce",
                str(args.warmup_bruteforce),
                "--build-progress-interval",
                str(args.build_progress_interval),
            ]
        )

    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return json.loads(completed.stdout)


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(path: Path, summary_rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    lines = [
        "# 算法层实验汇总",
        "",
        "## 实验配置",
        "",
        f"- query 数量：`{config['query_limit']}`",
        f"- top-k：`{config['top_k']}`",
        f"- 方法：`{', '.join(config['methods'])}`",
        "",
        "## 汇总表",
        "",
        "| method | query_count | avg_build_seconds | avg_query_seconds | recall@1 | recall@5 | recall@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['method']} | {row['query_count']} | {row['avg_build_seconds']:.6f} | "
            f"{row['avg_query_seconds']:.6f} | {row['recall_at_1']:.4f} | "
            f"{row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} |"
        )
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
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12" fill="#222">{value_format.format(value)}</text>'
        )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{height - margin_bottom + 22}" text-anchor="middle" font-size="12" fill="#222">{label}</text>'
        )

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
        parts.append(
            f'<text x="{group_x + group_gap / 2:.1f}" y="{height - margin_bottom + 24}" text-anchor="middle" font-size="12" fill="#222">{metric_labels[group_idx]}</text>'
        )
        for method_idx, row in enumerate(rows):
            value = float(row[metric])
            x = group_x + 20 + method_idx * (bar_width + 10)
            bar_height = chart_height * value
            y = height - margin_bottom - bar_height
            color = colors[method_idx % len(colors)]
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="11" fill="#222">{value:.3f}</text>'
            )

    legend_y = margin_top
    for idx, row in enumerate(rows):
        x = width - margin_right - 140
        y = legend_y + idx * 20
        color = colors[idx % len(colors)]
        parts.append(f'<rect x="{x}" y="{y}" width="12" height="12" fill="{color}"/>')
        parts.append(
            f'<text x="{x + 18}" y="{y + 11}" font-size="12" fill="#222">{row["method"]}</text>'
        )

    path.write_text("\n".join(parts + ["</svg>"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
