import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace


SERVER_PATH = (
    Path(__file__).resolve().parents[1]
    / "rag-anything-experiments"
    / "rag_scripts"
    / "rag_uvicorn_server_vllm.py"
)
SPEC = importlib.util.spec_from_file_location("rag_server_warmup_test", SERVER_PATH)
SERVER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SERVER)


class ModelServiceWarmupTests(unittest.IsolatedAsyncioTestCase):
    async def test_prewarms_embedding_and_generation_endpoints(self):
        calls = []

        async def embedding_func(texts):
            calls.append(("embedding", texts))
            return [[0.0, 1.0]]

        async def vision_model_func(prompt, **kwargs):
            calls.append(("generation", prompt, kwargs))
            return "OK"

        durations = await SERVER._prewarm_model_services(
            SimpleNamespace(
                embedding_func=embedding_func,
                vision_model_func=vision_model_func,
            )
        )

        self.assertEqual(calls[0], ("embedding", ["RAG service warmup"]))
        self.assertEqual(calls[1][0], "generation")
        self.assertEqual(calls[1][1], "Reply only with OK.")
        self.assertEqual(calls[1][2]["max_tokens"], 4)
        self.assertEqual(set(durations), {"embedding", "generation"})

    async def test_embedding_warmup_failure_does_not_block_generation(self):
        calls = []

        async def failing_embedding_func(_texts):
            raise RuntimeError("embedding unavailable")

        async def vision_model_func(prompt, **_kwargs):
            calls.append(prompt)
            return "OK"

        with self.assertLogs("app", level="WARNING") as logs:
            durations = await SERVER._prewarm_model_services(
                SimpleNamespace(
                    embedding_func=failing_embedding_func,
                    vision_model_func=vision_model_func,
                )
            )

        self.assertNotIn("embedding", durations)
        self.assertIn("generation", durations)
        self.assertEqual(calls, ["Reply only with OK."])
        self.assertTrue(
            any("Embedding warmup failed" in message for message in logs.output)
        )


if __name__ == "__main__":
    unittest.main()
