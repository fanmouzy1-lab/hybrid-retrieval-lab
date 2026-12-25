# Hybrid Retrieval Lab

[English](README.md) · [系统架构](docs/architecture.md) · [实验复现](docs/benchmarking.md)

一个源自本科毕业设计的中文知识库混合检索系统及实验框架，面向 RAG 的检索基础设施。项目统一实现和比较 BM25、HNSW、混合检索、暴力向量检索及单层图 ANN。

## 核心功能

- Python 自主实现 BM25、中文二元分词、可持久化倒排索引。
- 使用 BGE 中文嵌入模型和 `hnswlib` 完成向量检索。
- C++17 实现暴力检索和单层图 ANN 两种算法基线。
- 文档级加权 RRF 融合，支持 HNSW 头部保护和结果解释。
- 支持 MedicalRetrieval 评测、参数扫描、Pyserini 对照和四种本地演示。

## 毕设正式实验

MTEB MedicalRetrieval 数据集经过预处理后包含 100,999 个文档、114,292 个文本块。

![算法线查询延迟与系统线检索指标](docs/assets/benchmark-overview.png)

| 算法线（20 条查询） | Recall@10 | 平均查询时间 |
|---|---:|---:|
| Brute Force | 75% | 39.225 ms |
| HNSW | 75% | 1.042 ms |
| 单层图 ANN | 20% | 0.400 ms |

| 系统线（100 条查询） | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| BM25 | 31% | 0.2389 | 0.2557 |
| HNSW | 58% | 0.4871 | 0.5097 |
| Hybrid | 60% | 0.4906 | 0.5170 |

指标来自毕业论文最终实验，对应的原始汇总 CSV 位于 [`benchmarks/medical_retrieval/`](benchmarks/medical_retrieval/)。

## 快速体验

建议使用 Python 3.12，先在当前项目创建并激活虚拟环境。安装依赖后即可使用合成语料离线运行三种检索。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -e '.[vector]'
python examples/quickstart.py
```

如需体验轻量词法检索，安装 `python -m pip install -e .`，执行 `python examples/quickstart.py --bm25-only`。完整数据集实验、C++ 编译和演示启动方式见 [英文 README](README.md#run-the-research-pipeline) 与[实验复现指南](docs/benchmarking.md)。

## 项目来源

本科毕业论文《基于分层可导航小世界图的中文知识库混合检索算法研究》。项目代码采用 [MIT 许可](LICENSE)，数据集和模型采用各自的许可。
