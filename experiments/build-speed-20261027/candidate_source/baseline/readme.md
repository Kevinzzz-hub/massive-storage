# 作品提交与替换说明

本包按《作品提交补充说明》的赛题一要求整理，沿用原正式提交名称和唯一顶层目录。进入顶层目录下的 baseline 后，里面即为运行项目根目录。网盘完整包包含全量RAG_STORAGE；若完整ZIP超过500 MB，官网包省略RAG_STORAGE，其余代码、配置、解析证据、替换说明一致。不能把省略索引的官网包当作完整独立运行包。

## 必需项目

1. baseline/raganything/：完整模块目录。
2. baseline/rag-anything-experiments/rag_scripts/rag_build_index_vllm.py。
3. baseline/rag-anything-experiments/rag_scripts/rag_uvicorn_server_vllm.py。
4. baseline/RAG_STORAGE/：原全量索引全部13个文件，完整包与本机原索引逐文件SHA256一致；官网包依说明省略。
5. baseline/.env：最终v8配置，仅在末尾覆盖提交副本的相对路径。
6. 本readme、replacement_paths.txt及manifest.json：具体替换文件与校验信息。

## 替换与迁移

将 baseline/raganything/ 整个目录替换到原项目的同名路径，并覆盖 replacement_paths.txt 中列出的附加文件；复制 baseline/.env 到项目根目录。完整包的 baseline/RAG_STORAGE/ 原样复制为 .env 指定的目录。官网包需从同步提交的完整包取得同一份索引。startup_config.py、compact_graph_extraction.py、local_services/、scripts/bailian_api.py 与新增路径工具是必要附加依赖，不能只复制两个主脚本。

另外附上 baseline/mineru-parsed/ 的100份原内容列表及1433张原图片，支持原文/表格/图像证据读取；不含多份重复PDF、中间模型JSON或模型权重。应与索引一起保留。原模型文件、嵌入/重排服务与运行环境仍由已有环境提供。

在 Linux/WSL 中进入解压后的 baseline 目录，先运行：

```bash
python scripts/adapt_submission_paths.py --check
python scripts/adapt_submission_paths.py
```

第一次命令检查所有内容列表引用的图片，第二次只在提交副本中把索引内旧解析路径替换为本机解压路径，并在 .run/path_backups/ 保留被修改文件原本。包内索引仍是未修改原字节。不要在原测试索引上运行迁移工具。路径适配不调用模型、不重新生成答案、不改变向量值。若重建索引，仍使用同一个解析目录。

.env 中 RAG_STORAGE、DOC_FILE_PATH、PARSER_OUTPUT_DIR、LOG_DIR 与日志缓存目录已覆盖为项目根目录下的相对路径。服务需从 baseline 目录启动。模型与嵌入端点、重排端点和本地模型缓存目录仍对应原测试机；迁移到评测环境必须按实际地址调整，不能把本机127.0.0.1或/mnt/d路径当成评测平台地址。索引embedding维度为1024，请使用一致的嵌入模型。

## 云端凭据与预算

最终验证生成/评分使用 qwen3.8-max-0902；QUERY_CLOUD_GENERATION=true。API密钥和credentials.json不在包内。评测环境要复现该云端模型，需在其私有环境执行 `python scripts/bailian_api.py configure` 配置自己的有效北京区域凭据；该配置操作本身不发起API请求。若外部环境不支持该云端接入，不能声称本包在其本地模型下仍有相同成绩。

随包保留累计预算账本（不含密钥），已有用量估算与未知预留合计53.598408元，授权累计上限60元，剩余6.401592元。打包没有新增API调用。不要删除账本、并行运行多个生成进程或绕过保护；更大规模新评测需要明确的后续预算授权及相应保护适配。

在依赖安装和端点适配完成后，可从 baseline 目录启动：

```bash
DOTENV_FILE=.env bash scripts/start_local_services.sh
DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_server
```

start_local_services.sh 用于原WSL/Windows本地桥和本地CPU重排；外部平台提供对应服务时直接使用其端点，不必启动本机桥。没有随包安装或打包虚拟环境、模型权重。

## 验证结果和附件

最终冻结推理版本公开题30/30、独立新题4/4，139项离线测试通过；这只是有限题集实测，不承诺隐藏题100%。历史9/10与4/6及失败保留，详见docs/OPTIMIZED_SUBMISSION_2026-10-07.md和verification_results/。提交版只有路径配置及通用路径适配附加工具的打包变化，核心代码保持已验证发布版本指纹。

根目录的方案设计文档与原创性声明从已有正式提交包原字节保留。方案设计文档属于历史方案，当前实现和结果以本readme与2026-10-07报告为准；未改写任何签署声明。

本次只在本机打包，尚未向官网、网盘或问卷上传。说明要求名称“赛题名称-队伍名称-华为账号.zip”；两个渠道应选择同一最终版本。完整包若超过500 MB，上传至个人网盘并在原说明二维码对应问卷填下载链接；官网提交不带索引的精简包。原说明中的9月29日是该文档记载的当期截止日期，本次没有把它解释为新的提交截止日期。
