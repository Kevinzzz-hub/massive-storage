# 本地评测工具 / Local evaluation tools

| 文件 | 用途 |
|---|---|
| `cloud8b_proxy.py` | OpenAI 兼容代理：把对话请求转发到云端同款 Qwen3-VL-8B，向量请求转到本地 bge-m3；严格拒绝非 OpenAI 标准字段，记录 token 用量与图片数。密钥只从本地凭据文件读取，从不打印。 |
| `strict_openai_proxy.py` | 只做字段校验的严格代理，用于检查与 vLLM 严格模式的兼容性。 |
| `fake_openai.py` | 立即返回的伪模型服务，用于测量自有代码耗时、比对改动前后请求是否一致。 |
| `dump_proxy.py` | 录制代理：保存每次发给模型的文字与图片，用于逐题诊断证据是否送达。 |
| `local_eval.py` | 批量生成答案并评分的脚本。 |

These tools need your own API credentials and the official competition data, neither of which is included.
