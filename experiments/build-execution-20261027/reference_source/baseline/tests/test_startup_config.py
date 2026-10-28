"""No-model regression checks for selected dotenv startup configuration."""

import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "rag-anything-experiments" / "rag_scripts"


class StartupConfigTests(unittest.TestCase):
    def test_selected_config_precedes_lightrag_class_defaults(self):
        for script in ("rag_build_index_vllm.py", "rag_uvicorn_server_vllm.py"):
            with self.subTest(script=script), tempfile.TemporaryDirectory() as tmp:
                config = Path(tmp) / "selected.env"
                config.write_text(
                    "CHUNK_SIZE=417\nMAX_ASYNC=3\n"
                    "EMBEDDING_FUNC_MAX_ASYNC=5\nMAX_GLEANING=2\n",
                    encoding="utf-8",
                )
                code = """
import runpy
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
ns = runpy.run_path(sys.argv[1], run_name="config_smoke")
from lightrag import LightRAG
fields = LightRAG.__dataclass_fields__
assert ns["CONFIG_SOURCE"] == "DOTENV_FILE"
assert fields["chunk_token_size"].default == 417
assert fields["llm_model_max_async"].default == 3
assert fields["embedding_func_max_async"].default == 5
assert fields["entity_extract_max_gleaning"].default == 2
"""
                env = os.environ.copy()
                env["DOTENV_FILE"] = str(config)
                env["CHUNK_SIZE"] = "999"
                result = subprocess.run(
                    [sys.executable, "-c", "import sys\n" + code, str(SCRIPTS / script), str(config)],
                    cwd=ROOT, env=env, text=True, capture_output=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-3000:])

    def test_effective_log_is_allowlisted(self):
        sys.path.insert(0, str(SCRIPTS))
        from startup_config import log_effective_lightrag

        class Instance:
            chunk_token_size = 417
            chunk_overlap_token_size = 40
            entity_extract_max_gleaning = 2
            llm_model_max_async = 3
            embedding_func_max_async = 5
            embedding_batch_num = 10
            max_parallel_insert = 4
            llm_model_kwargs = {"api_key": "should-not-appear"}

        class Wrapper:
            lightrag = Instance()

        import io
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger("startup_config_test")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            values = log_effective_lightrag(Wrapper(), "selected.env", logger)
        finally:
            logger.removeHandler(handler)
        self.assertEqual(values["chunk_token_size"], 417)
        self.assertNotIn("should-not-appear", stream.getvalue())
        self.assertIn("event=lightrag_config", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
