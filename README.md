# massive-storage 最终提交快照

2026-10-14 的正式版本按用户选择保留 **完整图谱 + mix + 原 `qwen3.8-max-0902`**。证据、图片扩展和视觉复核参数沿用原优化配置。raw 快速构建及其他简化开关全部关闭：新对照已发现 raw 查询遗漏关键原图和数值，不符合不损失准确率的要求。

[最终版本 Release：final-20261014](https://github.com/Kevinzzz-hub/massive-storage/releases/tag/final-20261014)

| 下载资产 | 用途 |
|---|---|
| [complete-submission-20261014.zip](https://github.com/Kevinzzz-hub/massive-storage/releases/download/final-20261014/complete-submission-20261014.zip) | 完整运行包，含全部13个原图谱索引文件及原 MinerU 解析证据 |
| [official-submission-20261014.zip](https://github.com/Kevinzzz-hub/massive-storage/releases/download/final-20261014/official-submission-20261014.zip) | 按超过500MB的补充要求省略索引的官网包；配合完整包使用 |

比赛使用的两个 ZIP 名称均须为 `Agentic AI 多模态表征与检索-whatarewegoingtoeat-hw_008618388139053_01.zip`，唯一顶层目录同名。Release 资产为便于下载采用英文名称；比赛上传前恢复正式中文文件名。GitHub 发布不等同于比赛官网或网盘问卷提交。

本仓库保持私有。源码位于 `baseline/`；大索引与原运行资产放在配套完整 Release 包，避免直接写入 Git 历史。两个包均带100份内容列表和1433张原图片，排除 API 密钥、私人凭据、模型权重、虚拟环境、实验索引、测试参考答案及完整调用日志。原签署声明和历史方案附件保留原字节。

## 运行与替换

先阅读 [baseline/readme.md](baseline/readme.md)。`raganything/`、两个主脚本、`startup_config.py`、`compact_graph_extraction.py`、**`index_profiles.py`**、`local_services/` 和运行脚本都需要保留；仅复制两个主脚本不足以运行。

Release 包的 `.env` 是原优化配置加解压路径覆盖，正式固定：

```dotenv
QUERY_MODE=mix
BUILD_RAW_EVIDENCE_ONLY=0
BUILD_RAW_BULK_INSERT=0
LIGHT_BUILD_CHUNKS_ONLY=0
BUILD_COMPACT_GRAPH_DESCRIPTIONS=0
```

仓库使用无凭据的 `baseline/.env.example`；源码检出时复制为 `.env`，并取得配套完整索引及解析证据。服务从 `baseline/` 启动。迁移先在解压副本上执行：

```bash
python3 scripts/adapt_submission_paths.py --check
python3 scripts/adapt_submission_paths.py
```

按实际评测机调整模型、1024维 bge-m3 嵌入、重排端点及本地模型缓存目录；部署依赖和权重不随包提供。准备好环境后，用交互终端配置自己的原 MAX 北京地域凭据，再启动服务：

```bash
python3 scripts/bailian_api.py configure
DOTENV_FILE=.env bash scripts/start_local_services.sh
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_server
```

平台已有模型服务时，配置其端点后直接启动 RAG 服务。新 Omni 接口只用于隔离实验，未迁移到正式生产入口；仓库中的原 `baseline.cloud-optimized.env` 用于溯源，运行请选择适配后的 `.env`。

## 验证与性能结论

| 验证 | 结果与范围 |
|---|---|
| 2026-10-07 原 MAX 冻结 v8 | 公开30/30、最终独立新题4/4，当时139项离线检查通过；是历史版本结果 |
| 2026-10-14 当前源码隔离 Omni | 完整 mix 30/30；raw 原盲评26/30，同答一致性辅助比较27/30；未验证独立新题 |
| 2026-10-14 当前源码离线回归 | 170项通过，20.182秒，无失败、跳过或网络调用尝试；本轮未重新运行生产 MAX 云端准确率测试 |
| raw 构建批量对照 | 同一100文档 raw 方案177.25秒降到127.48秒，减少28.08%，向量及源数据等价 |

Omni 成功30题完整路径1192.41秒，raw942.60秒，减少20.95%；但 raw 漏发关键 Figure4 并缺失四组数值，质量门槛未通过，因而未作为正式配置。不能将批量 raw 的内容等价推成删图谱后与完整方案质量等价。

当前源码实际指纹和打包核验以新 manifest 及配套核验记录为准；原 MAX 历史成绩不冒充当前源码的新一轮云端实测。本地有限题集和模型判分不保证隐藏题或原比赛86%准确率。榜单输入、硬件和计时边界未确认一致，也不能声称正式比赛时间已追平第一名。

完整记录见 [原 MAX 历史验证](baseline/docs/OPTIMIZED_SUBMISSION_2026-10-07.md)、[完整30题 Omni 对照](baseline/docs/QWEN_OMNI_FULL_AB_2026-10-14.md) 和 [raw 批量构建对照](baseline/docs/RAW_BULK_MEASUREMENTS_2026-10-13.md)。旧 [fixed-20261007 Release](https://github.com/Kevinzzz-hub/massive-storage/releases/tag/fixed-20261007) 保留。

原 MAX 累计估算及未知预留53.598408元，累计授权60元，剩余6.401592元；保留随包历史账本，不重置或通过多进程绕过保护。Omni 使用独立250万 token 授权账本，保护计量1671252，剩余828748；实际免费抵扣未核实，两本账互不抵扣。此次整理与发布没有新增模型 API 调用。
