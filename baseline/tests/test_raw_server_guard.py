"""Serve raw indexes in naive mode and isolate concurrent image assembly."""

import asyncio
import importlib.util
from itertools import cycle
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "rag-anything-experiments" / "rag_scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("raw_guard_server", SCRIPTS / "rag_uvicorn_server_vllm.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class RawServerGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_raw_index_rejects_mix_before_loading_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "chunks_only_index.json").write_text(json.dumps({
                "schema": 1, "mode": "chunks_only", "query_mode": "naive",
                "modal_description_mode": "raw",
            }))
            with patch.dict(os.environ, {"RAG_STORAGE": tmp, "BUILD_RAW_EVIDENCE_ONLY": "1"}), \
                 patch.object(server, "QUERY_MODE", "mix"):
                with self.assertRaisesRegex(RuntimeError, "requires QUERY_MODE=naive"):
                    async with server.lifespan(server.app):
                        self.fail("Incompatible index was served")

    async def test_raw_requests_do_not_share_source_state(self):
        class SharedEvidence:
            current = None
            active = 0
            peak_active = 0

            async def aquery(self, question, **kwargs):
                self.active += 1
                self.peak_active = max(self.peak_active, self.active)
                self.current = question
                await asyncio.sleep(0.01)
                response = self.current
                self.active -= 1
                return response

        rag = SharedEvidence()
        old_pool = getattr(server.app.state, "service_pool", None)
        old_lock = getattr(server.app.state, "raw_query_lock", None)
        server.app.state.service_pool = cycle([rag])
        server.app.state.raw_query_lock = asyncio.Lock()
        try:
            results = await asyncio.gather(
                server.query_endp(server.Query(question="alpha source"), None),
                server.query_endp(server.Query(question="beta source"), None),
            )
            self.assertEqual([row["answer"] for row in results], ["alpha source", "beta source"])
            self.assertEqual(rag.peak_active, 1)
        finally:
            server.app.state.service_pool = old_pool
            server.app.state.raw_query_lock = old_lock


if __name__ == "__main__":
    unittest.main()
