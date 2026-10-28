# 构建执行优化（待准确率组合验收）
独立实验目录；上一轮固定候选和正式main不变。
报告：[docs/build-execution-20261027](../../docs/build-execution-20261027/EXECUTION_RESULTS_2026-10-27.md)。
本轮配对100篇432.464→372.930秒；保存67.629→9.639秒。仅单次配对，不拿历史380秒当本轮基线，不含MinerU，不是官方成绩。
208项回归通过，113存储文件内容等价，11963条向量float32/float16按ID字节相同，模型请求体相同。
独立入口build_with_checkpoints.py；先按报告完成本机reference/execution对照。结构图谱相对旧完整语义图谱的准确率尚未验证，不自动合并、不交正式包。
交接ZIP SHA256：fdffa344423b5239c98276c03b47299a6d520e6e94faf69ea25ba997491b7abb