# 建库提速实验（待准确率验收）
此目录来自已经校验的本机交接包，不能直接当正式参赛包提交。
入口：[docs/build-speed-20261027](../../docs/build-speed-20261027/BUILD_HANDOFF_2026-10-27.md)。
在 WSL 中使用现有项目虚拟环境，设 BENCHMARK_PROJECT_ROOT 为项目路径、BENCHMARK_PARSED_ROOT 为 MinerU 解析目录；运行本目录 benchmark_build.py。
candidate_source/baseline/.env 仅用于断网测试。正式模型仍为原 MAX，问答准确率尚未验证。
本机100篇已解析文档建库380.202秒，不含MinerU。162项离线测试与3次真实检索通过，仅证明实现和证据链路。
历史预算账本、私有密钥、模型和索引未放入新交接材料；正式main和推荐fixed-20261007保持原样。
交接原ZIP SHA256：d3bc7a780937772089a7bee9596cd66558834d3e362e6ede2119a4367bd27a98