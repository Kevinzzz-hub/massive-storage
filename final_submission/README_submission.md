# 赛题一 Agentic AI 多模态表征与检索 —— 作品说明（2026-11 决赛提交）

队伍：whatarewegoingtoeat

本作品基于官方代码包 `RAG-Anything-30QAs`，**完全按官方流程运行**，模型只使用官方提供的 Qwen3-VL-8B-Instruct、bge-m3、bge-reranker-v2-m3（OpenAI 兼容接口，vLLM 部署即可），不调用任何外部或云端服务。

## 一、使用方法

1. 把本包 `baseline/` 目录下的全部内容复制到官方代码根目录（`RAG-Anything-30QAs/`），同名文件覆盖。需要替换和新增的路径见第三节。
2. 按评测环境修改 `.env` 中的服务地址和模型名（见第二节）。
3. 按官方命令运行，不需要任何额外参数：

```bash
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_build     # 构建索引
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_server    # 启动查询服务（http://127.0.0.1:8080/query）
DOTENV_FILE=.env bash rag-anything-experiments/start.sh unidocbench_rag # 评测
```

- 构建：读取 `DOC_FILE_PATH` 下全部 `*_content_list.json`，通过 `EMBEDDING_BINDING_HOST` 的 bge-m3 服务生成向量，索引写入 `RAG_STORAGE`。构建过程不调用大模型。结束时 `build_time` 写入 `{BENCHMARK_NAME}_results/timings.json`（计时覆盖整个构建进程）。
- 查询：自动使用 `.env` 中 `RAG_STORAGE` 指向的索引（即刚构建的索引）和 `DOC_FILE_PATH` 指向的文档。首次启动会在 `./runtime/` 下生成一份只读副本并预热证据缓存，原索引和原文档不被修改。若 `RAG_STORAGE` 中没有索引（未执行构建），则使用随包的 `RAG_STORAGE/`（188 篇全量索引）。
- 已在本地按上述官方命令、官方 `uv.lock` 依赖版本（lightrag-hku 1.5.4 环境）完整验证：构建、启动、30 题评测和评分全部通过。

## 二、`.env` 中需要按评测环境确认的项

| 配置项 | 本包默认值 | 说明 |
|---|---|---|
| `LLM_BINDING_HOST` / `VLLM_BINDING_HOST` | `http://127.0.0.1:8100/v1` | Qwen3-VL-8B-Instruct 服务地址 |
| `LLM_MODEL` / `VLLM_MODEL` | `/hdd/lmq/model/Qwen3-VL-8B-Instruct` | 与 vLLM `--served-model-name` 一致 |
| `EMBEDDING_BINDING_HOST` / `EMBEDDING_MODEL` | `http://127.0.0.1:8001/v1`、`/hdd/lmq/model/bge-m3` | bge-m3 服务 |
| `RERANK_ENDPOINT` / `RERANK_MODEL` | `http://127.0.0.1:8002/v1/rerank`、`/hdd/lmq/model/bge-reranker-v2-m3` | 重排服务 |
| `JUDGER_BINDING_HOST` / `JUDGER_MODEL` | 同 Qwen3-VL-8B | 官方评分脚本使用 |
| `DOC_FILE_PATH` | `./mineru-parsed-300QAs` | 测试集 MinerU 解析结果目录 |
| `RAG_STORAGE` | `./RAG_STORAGE_BUILD` | 构建输出目录。构建始终是完整的冷启动：若该目录已有索引（例如随包的 `RAG_STORAGE`），会先改名为 `*_previous_<时间>` 保留、不复用，再对全部文档重新构建 |
| `BENCHMARK_NAME` / `BENCH_QUERIES` | `UNIDOCBENCH_300QAs_30`、`queries_final_30.json` | 结果目录与测试问题 |

`BASELINE_SEARCH_TIME`、`BASELINE_BUILD_TIME` 未填写，请按评测基准填入（不填时 `start.sh` 跳过最终分数计算）。其余参数为本作品的检索与作答参数，请勿修改。

## 三、替换 / 新增的文件路径（相对官方代码根目录）

替换：
- `raganything/`（整个目录，含新增模块 `answer_rules.py`、`ocr_repair.py`、`source_recovery.py`、`procedure_focus.py`、`visual_grounding.py`、`evidence_selection.py`、`page_evidence.py`、`visual_recall.py`、`telemetry.py`）
- `rag-anything-experiments/rag_scripts/rag_build_index_vllm.py`
- `rag-anything-experiments/rag_scripts/rag_uvicorn_server_vllm.py`
- `.env`

新增：
- `rag-anything-experiments/rag_scripts/`：`build_core.py`、`http_global_encoder.py`、`structural_graph.py`、`structural_execution.py`、`startup_config.py`、`index_profiles.py`、`compact_graph_extraction.py`、`grouped_graph_extraction.py`
- `lightrag/`：随包携带的 lightrag-hku 1.4.9.11（MIT 许可，未修改，已去掉不使用的 WebUI 资源）。本作品在该版本上开发和测试；构建和查询入口会优先加载这一份，与环境中安装的 lightrag 版本无关。它依赖的第三方库均已包含在官方环境中，无需安装任何东西。
- `scripts/start_query.py`、`scripts/bailian_api.py`、`prepare_runtime.py`、`local_services/`（`streaming_vector_loader.py` 等）、`tiktoken_cache/`（离线分词缓存）
- `RAG_STORAGE/`：188 篇全量索引（仅网盘完整包提供）

本包不附带 MinerU 解析资料，构建和查询都直接读取评测环境 `DOC_FILE_PATH`（默认 `./mineru-parsed-300QAs`）下的全部文档，文档数量和名称不做任何固定校验。

不需要替换官方的 `run.sh`、`start.sh`、`pyproject.toml`、`uv.lock`。

## 四、方法概述

- **构建**：对 MinerU 的 content list 做确定性结构化建图（文档—页面—文本块/表格/图片—标题层级），不调用大模型；全库文本块一次性批量并发向量化，实体与关系向量取来源文本块的 token 加权平均。构建前修复 OCR 中“逐字母空格”“上下标包裹”等错误。
- **查询**：mix 检索 + bge-reranker 重排 + 结构化证据（原始表格行、原文段落、图表所在页及后一页开头），为图片预留上下文预算，最多 6 张原图交给 Qwen3-VL-8B 作答；精简作答规则约束“只依据证据、列全条目、事实不串主体”。模型因上下文超长或个别图片被拒时，自动减少证据或去掉问题图片重试，避免整题失败。
- 所有请求只使用 OpenAI 标准字段，兼容 vLLM 严格校验。

详细设计见《方案设计文档》。

- `QUERY_OMIT_REFERENCES=true`（.env）：作答时不再在答案末尾生成参考文献列表，只输出答案本身，缩短生成时间；设为 false 恢复原行为。

- `QUERY_ANSWER_STYLE=complete`（.env）：作答时先直接回答，再列出证据中与问题相关的具体数值、组成部分（不编造）；设为 concise 恢复简洁作答。

- 原始 PDF 页面证据：渲染 MinerU 目录中的 `*_origin.pdf` 页面供 VLM 参考；优先用 PyMuPDF，未安装时改用官方环境自带的 pypdfium2（mineru 的依赖），二者都没有时自动跳过。
