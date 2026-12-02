# Multimodal Document RAG for UniDoc-Bench · 多模态文档检索问答

**2026 全国大学生信息存储技术竞赛 · 赛题一「Agentic AI 多模态表征与检索」 · Team `whatarewegoingtoeat`**

[中文](#中文) | [English](#english)

---

## 中文

### 项目简介

赛题要求在 **RAG-Anything + LightRAG** 官方框架上，对 188 篇 MinerU 解析好的多模态 PDF（文字、表格、图表、照片混排）构建索引，并用主办方固定的三个开源模型回答问题：

| 角色 | 模型 |
|---|---|
| 生成 / 看图作答 | Qwen3-VL-8B-Instruct（vLLM） |
| 向量 | bge-m3 |
| 重排 | bge-reranker-v2-m3 |

评分 = 准确率（Qwen3-VL-8B 判分）+ 检索速度分（±1）+ **小规模数据建库速度分（最多 +5）**。模型不能换，只能在索引结构、检索策略、证据组织和作答方式上下功夫。

### 成绩

| 阶段 | 准确率 | 检索时间 | 小规模建库时间 | 总分 | 名次 |
|---|---|---|---|---|---|
| 初赛 | 86.00% | 435.4 s | **3973.9 s** | 82.86 | 第 5 |
| 决赛（完整隐藏测试集） | 76.87% | 703.0 s | **3.17 s** | 81.75 | 第 10 |

- **建库提速约 1250 倍**：初赛时建库要调用大模型抽取实体关系，小规模数据就要一个多小时，速度分基本丢光；决赛改成“确定性结构化建图 + 全局批量向量化”，构建过程不调用任何大模型，降到 3 秒级，在所有队伍中属于最快一档。
- **准确率没有守住**：决赛我们在 30 道公开题上用官方评分方式稳定拿到 27/30（90%），但在主办方的完整隐藏测试集上只有 76.87%。复盘见下文“经验教训”。

### 系统结构

```mermaid
flowchart LR
  A[MinerU 解析结果<br/>content_list / 图片 / origin.pdf] --> B[OCR 修复<br/>（词表来自语料本身）]
  B --> C[确定性结构化建图<br/>文档-页面-块-表格-图片-标题]
  C --> D[全局批量向量化<br/>bge-m3，去重后一次性并发]
  D --> E[(索引<br/>chunks / 实体 / 关系向量 + 图)]
  Q[问题] --> F[mix 检索<br/>块 40 + 实体 30]
  E --> F
  F --> G[bge-reranker 重排 Top-6]
  G --> H[结构化证据补充<br/>原始表格行 / 原文段落 / 相邻页]
  H --> I[原始 PDF 页面证据<br/>pypdfium2 现场渲染]
  I --> J[Qwen3-VL-8B 作答<br/>≤6 张原图 + 文字证据]
  J --> K[答案]
```

### 关键设计

1. **建库不调用大模型。** 文档、页面、文本块、表格、图片和标题层级之间的包含、相邻关系，直接从 MinerU 的解析结构生成；实体与关系描述由原文和标题构成。同一输入每次得到完全相同的索引，没有随机性。
2. **全局批量向量化。** 先规划全库切块，对 15,554 段去重文本一次性分批并发请求 bge-m3（每批 64 条，8 路并发）；28,143 个实体与关系向量不再单独请求，而是用来源文本块向量的 token 加权平均得到。存储层在全部文档插入后统一落盘。
3. **证据组织优先保证图片能被看到。** 上下文预算中为图片单独预留空间，最多 6 张原图连同原始表格行、原文段落一起交给 VLM，避免长文本把图片证据挤掉。
4. **原始 PDF 页面证据。** 遇到没有文字说明的徽标、期刊封面、产品宣传图时，查询阶段现场渲染原始 PDF 的相关页面或局部交给 VLM。官方环境没有 PyMuPDF，我们写了一个基于 pypdfium2（mineru 的依赖）的兼容层，让这项能力在评测环境中真正生效。这一项让本地准确率从 25/30 提到 27/30。
5. **作答方式。** 一组很短的作答规则（只依据证据、列全条目、事实不串主体），加上“先直接回答，再列出相关数值和组成部分”，并去掉答案末尾的参考文献列表以缩短生成。
6. **稳健性。** 所有请求只使用 OpenAI 标准字段，能通过 vLLM 的严格校验；遇到上下文超长或个别图片被拒（HTTP 400）时，自动减少证据或去掉可疑图片重试；整题失败时退回纯文本作答，服务始终返回 200，不会让官方评测脚本中断。
7. **版本隔离。** 官方环境锁定 lightrag-hku 1.5.4，我们在 1.4.9.11 上开发，提交时随包携带未修改的 1.4.9.11 并优先加载，避免版本接口差异。

### 实验记录（30 道公开题）

| 改动 | 结果 | 结论 |
|---|---|---|
| 去掉答案末尾参考文献 | 输出 token 约 −15%，准确率不变 | 保留 |
| “完整作答”风格 | 6 轮均值 25.7 vs 基线 24.4（9 轮） | 保留 |
| 原始 PDF 页面证据在官方环境生效（pypdfium2 兼容层） | 官方评分连续 3 轮 25 → 27，错题集合稳定 | 保留 |
| 用整页图替换裁剪图 | 3 轮均值 23.0 | 放弃：每张图在画面中变小，细节看不清 |
| 模型回答“没有信息”时追问一次 | 7 次触发中 6 次仍坚持原答案 | 放弃 |
| 精简证据（输入 −20%） | 均值 25.7，与完整作答持平 | 单独有效，但与完整作答叠加后降到 23.3，放弃 |
| 针对题型补充细则 | 3 轮均值 23.3 | 放弃：规则越细，8B 模型越容易出错 |

详细的设计说明见 [`docs/design.md`](docs/design.md)，完整实验过程见 [`docs/experiments.md`](docs/experiments.md)。

### 经验教训

1. **30 道公开题当验证集太小了。** 本地 90% 与隐藏测试集 76.87% 之间的差距说明，我们有相当一部分改动只在这 30 题上有效。更好的做法是从同分布数据里构造更大的验证集，并区分“通用能力提升”和“修好了某几道题”。
2. **一次结果不算数。** 同一配置在 30 题上能在 21～26 之间波动，必须多轮取均值，并用和正式评测一致的判分方式（我们中途发现本地判分模型比官方更严格）。
3. **环境一致性决定了功能是否真的生效。** “原始 PDF 页面证据”在开发机上一直有效，到了官方环境却因为缺少 PyMuPDF 静默关闭。所有测试都应在与评测完全一致的依赖环境中做，并检查关键功能是否真的触发。
4. **速度分是确定性的收益。** 准确率受模型能力和随机性限制，而建库速度可以通过工程手段稳定拿满。初赛建库一个多小时，到决赛的 3 秒，这是本项目最扎实的工程成果。

### 仓库结构

```
final_submission/        决赛提交代码（覆盖到官方 RAG-Anything-30QAs 根目录使用）
  raganything/           查询、证据组织、作答规则、页面证据与 pypdfium2 兼容层等
  rag-anything-experiments/rag_scripts/   建库入口、结构化建图、全局批量向量化、查询服务
  scripts/  local_services/  prepare_runtime.py
  .env.example           提交时使用的配置（不含任何密钥）
tools/eval/              本地评测工具：OpenAI 兼容代理、伪服务、请求录制、评分脚本
docs/                    方案设计文档、实验记录
archive/preliminary-2026-10/   初赛阶段（10 月）的提交快照与建库提速实验记录
```

### 如何运行

1. 从主办方获取官方代码包 `RAG-Anything-30QAs` 和 MinerU 解析数据（本仓库不包含比赛数据、题目和答案）。
2. 用 vLLM 部署三个模型（默认端口：Qwen3-VL-8B 8100、bge-m3 8001、reranker 8002）。
3. 把 `final_submission/` 下的内容复制到官方代码根目录覆盖，把 `.env.example` 改名为 `.env` 并按实际环境修改服务地址；另需放入 lightrag-hku 1.4.9.11 源码（`pip download lightrag-hku==1.4.9.11` 后解压出 `lightrag/` 目录）。
4. 执行官方三条命令：

```bash
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_build
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_server
DOTENV_FILE=.env bash rag-anything-experiments/start.sh unidocbench_rag
```

### 致谢与许可

基于 [RAG-Anything](https://github.com/HKUDS/RAG-Anything) 与 [LightRAG](https://github.com/HKUDS/LightRAG)（均为 MIT 许可），文档解析使用 [MinerU](https://github.com/opendatalab/MinerU)。本仓库代码以 MIT 许可发布。比赛数据、题目与官方代码包版权归主办方所有，未包含在本仓库中。

---

## English

### Overview

This repository contains our solution to Track 1 (*Agentic AI Multimodal Representation & Retrieval*) of the 2026 National College Information Storage Technology Competition. On top of the official **RAG-Anything + LightRAG** framework, the task is to index 188 MinerU-parsed multimodal PDFs (mixed text, tables, charts and photos) and answer questions with three fixed open models: **Qwen3-VL-8B-Instruct** (generation / visual QA via vLLM), **bge-m3** (embeddings) and **bge-reranker-v2-m3** (reranking).

Score = accuracy (judged by Qwen3-VL-8B) + retrieval-speed bonus (±1) + **index-build-speed bonus (up to +5)**. The models cannot be changed; all gains must come from index structure, retrieval, evidence assembly and answering strategy.

### Results

| Round | Accuracy | Retrieval time | Build time (small set) | Total | Rank |
|---|---|---|---|---|---|
| Preliminary | 86.00% | 435.4 s | **3973.9 s** | 82.86 | 5th |
| Final (full hidden test set) | 76.87% | 703.0 s | **3.17 s** | 81.75 | 10th |

- **~1250× faster index build.** The preliminary build used LLM-based entity/relation extraction and took over an hour on the small dataset. For the final we replaced it with a *deterministic structural graph + global batched embedding* pipeline that makes no LLM calls during build, bringing it down to ~3 s — among the fastest of all teams.
- **Accuracy did not generalize.** We scored a stable 27/30 (90%) on the 30 public questions with the official judge, but 76.87% on the organizers' hidden set. See *Lessons learned*.

### Key ideas

1. **LLM-free, deterministic index build.** Document / page / chunk / table / image / heading containment and adjacency come straight from MinerU's structure; entity and relation descriptions are built from source text and headings. The same input always yields the same index.
2. **Global batched embedding.** All chunks are planned first, then 15,554 unique texts are embedded in one concurrent batch run (64 per request, 8-way concurrency). The 28,143 entity/relation vectors are token-weighted means of their source chunk vectors instead of separate requests. Storage is flushed once at the end.
3. **Image-aware evidence budget.** Part of the context budget is reserved for images, so up to 6 source images plus raw table rows and passages reach the VLM without being crowded out by long text.
4. **Original-PDF page evidence.** For logos, journal covers and product photos without captions, the relevant original PDF page (or region) is rendered at query time. The official environment lacks PyMuPDF, so we added a small fitz-compatible layer on top of pypdfium2 (already a MinerU dependency). This alone raised our public-set score from 25/30 to 27/30.
5. **Answering.** A short rule set (answer only from evidence, list every matching item, never transfer facts between subjects), a "direct answer, then the supporting specifics" style, and no trailing reference list.
6. **Robustness.** Only standard OpenAI fields (passes vLLM strict validation); automatic evidence/image reduction on HTTP 400; text-only fallback so the server always returns 200 and never aborts the official benchmark.
7. **Version pinning.** We ship the unmodified lightrag-hku 1.4.9.11 we developed on and load it first, avoiding API changes in the officially pinned 1.5.4.

### Experiments (30 public questions)

| Change | Result | Decision |
|---|---|---|
| Drop trailing reference list | ~15% fewer output tokens, same accuracy | kept |
| "Complete answer" style | mean 25.7 over 6 runs vs. 24.4 baseline (9 runs) | kept |
| Enable original-PDF page evidence in the official env (pypdfium2) | official judge 25 → 27, three identical runs | kept |
| Replace crops with full-page images | mean 23.0 | dropped – details too small |
| Re-ask when the model says "not found" | 6 of 7 retries kept the refusal | dropped |
| Leaner evidence (−20% input) | 25.7 alone, 23.3 combined with complete style | dropped |
| Question-type-specific rules | mean 23.3 | dropped – more rules hurt an 8B model |

See [`docs/design.md`](docs/design.md) (design document, Chinese) and [`docs/experiments.md`](docs/experiments.md) for details. The preliminary-round snapshot and build-speed experiments are kept under [`archive/preliminary-2026-10/`](archive/preliminary-2026-10/).

### Lessons learned

1. **30 public questions are too small a dev set.** The gap between 90% locally and 76.87% on the hidden set shows that part of our tuning only helped those 30 questions. A larger in-distribution validation set is essential.
2. **Never trust a single run.** The same config ranged from 21 to 26 out of 30; use repeated runs and the exact official judge.
3. **Environment parity matters.** A feature that worked on our dev machine was silently disabled in the official environment by a missing dependency. Test in an identical environment and verify that key features actually fire.
4. **Speed is the reliable win.** Accuracy is bounded by the fixed 8B model and noise, while build speed can be engineered deterministically — from over an hour to ~3 s.

### Running

Obtain the official `RAG-Anything-30QAs` package and the MinerU-parsed data from the organizers (no competition data, questions or answers are included here). Serve the three models with vLLM (default ports 8100 / 8001 / 8002), copy `final_submission/` over the official root, rename `.env.example` to `.env`, add the lightrag-hku 1.4.9.11 source as `lightrag/`, then run the three official commands shown in the Chinese section above.

### Acknowledgements & license

Built on [RAG-Anything](https://github.com/HKUDS/RAG-Anything) and [LightRAG](https://github.com/HKUDS/LightRAG) (MIT); parsing by [MinerU](https://github.com/opendatalab/MinerU). Our code is released under the MIT license. Competition data, questions and the official code package belong to the organizers and are not included.
