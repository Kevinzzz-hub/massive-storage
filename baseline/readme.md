# 最终提交与运行说明（2026-10-14）

正式配置按用户确认保留 **完整图谱索引、`QUERY_MODE=mix`、原 `qwen3.8-max-0902` 云端答案生成**。沿用 `baseline.cloud-optimized.env` 的证据、图片扩展和视觉复核设置；不采用本次发现质量下降的 raw 快速方案。本说明和包内 `manifest.json` 记录当前提交快照，历史方案文档及历史成绩保留原日期。

## 两个提交包

ZIP 文件名和唯一顶层目录均为：

```text
Agentic AI 多模态表征与检索-whatarewegoingtoeat-hw_008618388139053_01
```

进入顶层目录下的 `baseline/` 即为运行项目根目录。

| 渠道 | 内容 | 使用方式 |
|---|---|---|
| 网盘完整包 | 源码、配置、全部13个原索引文件、原解析证据、说明及核验记录 | 完整运行包；索引原始字节的 SHA256 见 manifest |
| 官网提交包 | 同版源码、配置、解析证据与说明，按超过500MB的补充要求省略 `RAG_STORAGE/` | 需从配套完整包取得同一份全量索引，不能独立运行 |

两个渠道均包含100份原 `*_content_list.json` 和1433张原图片，供原文、表格和图片证据读取。它们是运行资产。包内不含 API 密钥、私人凭据、模型权重、虚拟环境、实验 raw 索引、测试参考答案或完整调用日志。

GitHub Release 为便于下载使用英文资产名 `complete-submission-20261014.zip` 和 `official-submission-20261014.zip`；下载后用于比赛上传时，恢复上面的正式中文 ZIP 文件名。两个渠道必须同步使用同一最终版本。原补充说明中的9月29日是当期文档记载的截止日期，本说明不将其解释为新截止日期；GitHub 发布不等同于已向比赛官网、网盘问卷提交。

## 替换文件与配置

覆盖完整的 `raganything/`，以及 `replacement_paths.txt` 中列出的文件。两个主入口为：

```text
rag-anything-experiments/rag_scripts/rag_build_index_vllm.py
rag-anything-experiments/rag_scripts/rag_uvicorn_server_vllm.py
```

同目录的 `startup_config.py`、`compact_graph_extraction.py`、**`index_profiles.py`**，以及 `local_services/`、`scripts/` 是必要依赖；不能只复制两个主脚本。将配套 `RAG_STORAGE/`、`mineru-parsed/` 和 `.env` 放在 `baseline/` 下。当前源码实际指纹见 `manifest.json`，不能用旧测试版本的指纹代替当前指纹。

`.env` 以原优化配置为基础，仅在末尾覆盖解压后的数据、日志和缓存路径，并显式固定：

```dotenv
QUERY_MODE=mix
BUILD_RAW_EVIDENCE_ONLY=0
BUILD_RAW_BULK_INSERT=0
LIGHT_BUILD_CHUNKS_ONLY=0
BUILD_COMPACT_GRAPH_DESCRIPTIONS=0
```

原配置中重复键按最后一次赋值生效。保留最多8张来源图片、结构化证据 top_k=4、34000字符结构化证据、24000字符原文、6144输出 token 和视觉复核；不在打包时整理或缩减这些参数。原 `baseline.cloud-optimized.env` 同时作为配置来源保留，其绝对路径只描述原测试机，运行请选择包内 `.env`。

## 解压、迁移和启动

推荐 Linux/WSL；Windows 解压请选择短目录。以下命令均在解压后的 `baseline/` 运行。

先核查原图片，再适配**解压副本**中的旧数据路径：

```bash
python3 scripts/adapt_submission_paths.py --check
python3 scripts/adapt_submission_paths.py
```

路径工具不调用模型，只替换索引内旧解析目录前缀，原文件备份保留在 `.run/path_backups/`。完整 ZIP 中的索引仍为原字节；适配后路径和文件指纹会改变，向量值不应改变。不要把工具指向原测试索引；官网包须先补齐全量索引。

已有环境可继续使用；新环境先安装锁定的项目依赖：

```bash
bash scripts/bootstrap_baseline.sh
```

随后按实际环境调整 `.env` 的模型端点、嵌入端点、重排端点、`BASELINE_DATA_DIR`、`RERANK_ENV_DIR`、`RERANK_MODEL_CACHE` 和 `UV_CACHE_DIR`。原 `127.0.0.1`、`/mnt/d` 和 `/home/kevin` 设置不能直接视为评测机地址。需要与原索引一致的 bge-m3 1024维嵌入；本地桥所用模型及 bge-reranker-v2-m3 权重、重排独立环境由已有环境或评测平台提供，项目依赖安装不自动提供这些服务。

在交互终端配置评测环境自己的原 MAX 北京地域凭据：

```bash
python3 scripts/bailian_api.py configure
python3 scripts/bailian_api.py status
```

密钥输入隐藏，保存到私有 `.run/bailian_api/credentials.json`；这两个命令不发起模型请求。工具提示中的旧10元测试说明属于历史配置提示，当前生产生成器的累计保护上限为60元，随包账本不得清零。新 Omni 密钥与端点用于隔离实验，不作为该生产入口的直接替换配置。

本机 WSL/Windows 桥和重排环境已准备好时启动：

```bash
DOTENV_FILE=.env bash scripts/start_local_services.sh
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_server
```

评测平台已有对应模型服务时，配置其端点后直接启动 `run_rag_server`。服务默认监听 `127.0.0.1:8080`，查询入口 `/query`；启动不等同于完成模型请求或端到端评测。

需要重建时使用新的索引目录，保留随包原索引；构建仍需要本地文本/多模态模型及嵌入服务：

```bash
cp .env .env.rebuild
printf '\nRAG_STORAGE=./RAG_STORAGE_REBUILD\n' >> .env.rebuild
DOTENV_FILE=.env.rebuild bash rag-anything-experiments/run.sh run_rag_build
```

该命令读取已有 MinerU 内容列表，不重新解析原 PDF。完成后在选用的配置中明确指向新索引。默认完整图谱构建仍包含模态描述、实体和关系生成；本次没有通过关闭这些步骤实现正式版本提速。

## 测试结论与时间限制

| 日期与版本 | 已完成结果 | 对本提交的含义 |
|---|---|---|
| 2026-10-07，原 MAX 冻结 v8 | 公开30/30、最终独立新题4/4；当时139项离线检查通过 | 历史验证，保留原记录；不能称当前源码逐字节等于当时版本 |
| 2026-10-14，当前源码隔离 Omni 对照 | 完整 mix 为30/30；raw 初次盲评26/30，同答统一评分辅助比较27/30 | 支持保留完整路径；未把生产 MAX 切换为 Omni |
| 2026-10-14，当前源码离线回归 | 170项通过，20.182秒，无失败或跳过，无网络调用尝试 | 不消耗模型额度；生产 MAX 没有在本轮重新做云端准确率测试 |

完整 Omni 成功30题为1192.41秒，raw为942.60秒，减少20.95%；有一次失败请求另计39.03秒。raw漏发关键 Figure4 并遗漏数值，因而不符合不损失准确率的要求。同一 raw 方案100文档逐文构建177.25秒、批量127.48秒，减少28.08%，验证的是同一 raw 索引内容的批量等价，不能证明删去图谱后与完整路径质量等价。

这些是有限题集的本地测试，生成和判分使用同一模型；不能保证隐藏题准确率，也不能保证原比赛86%不变。榜单“小规模”数据、硬件和计时边界未确认与本机相同，不能据此声称已追平第一名19.898秒，或已在保持准确率的前提下压低正式比赛时间。细节见 `docs/OPTIMIZED_SUBMISSION_2026-10-07.md`、`docs/QWEN_OMNI_FULL_AB_2026-10-14.md` 和 raw 构建报告；最新打包及离线核验以配套记录为准。

## 预算与原附件

原 MAX 累计费用估算及未知预留为53.598408元，授权累计上限60元，剩余6.401592元。随包保留无密钥的历史账本；不要删除、重置账本或并行运行多个付费生成进程。账本锁只在进程内生效，现有余量不承诺支持完整新一轮评测。

隔离 Omni 实验另有250万 token 授权上限，已知用量1597393加未知失败预留73859，保护计量1671252，余828748。两本账不能互相抵扣；token记录不证明供应商实际免费抵扣。此次打包与发布不新增模型 API 调用。

顶层 `方案设计文档.docx`、`作品原创性声明.docx` 从原正式附件保留原字节。历史方案与当前实现差异以本说明及2026-10-14报告为准，未改写签署声明。
