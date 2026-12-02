import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


SERVER_PATH = (
    Path(__file__).resolve().parents[1]
    / "rag-anything-experiments"
    / "rag_scripts"
    / "rag_uvicorn_server_vllm.py"
)
SPEC = importlib.util.spec_from_file_location("rag_server_rerank_test", SERVER_PATH)
SERVER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SERVER)


class _FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "results": [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.8},
            ]
        }


class _FakeAsyncClient:
    payload = None

    def __init__(self, **_kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, _url, **kwargs):
        type(self).payload = kwargs["json"]
        return _FakeResponse()


class RerankCandidateLimitTests(unittest.IsolatedAsyncioTestCase):
    def test_disabled_limit_preserves_all_candidates(self):
        documents = ["d0", "d1", "d2"]
        selected, indices = SERVER._limit_rerank_candidates("question", documents, 0, 2)

        self.assertIs(selected, documents)
        self.assertEqual(indices, [0, 1, 2])

    def test_limit_never_drops_below_requested_top_n(self):
        documents = [f"d{i}" for i in range(8)]
        selected, indices = SERVER._limit_rerank_candidates("question", documents, 2, 4)

        self.assertEqual(selected, documents[:4])
        self.assertEqual(indices, [0, 1, 2, 3])

    def test_lexical_backfill_keeps_late_exact_match(self):
        documents = [
            "generic overview",
            "general water management",
            "unrelated appendix",
            "another generic section",
            "McDixon Apple Orchard container shrubs water purification",
            "unrelated references",
        ]
        selected, indices = SERVER._limit_rerank_candidates(
            "How does water flow from container shrubs at McDixon Apple Orchard?",
            documents,
            4,
            1,
        )

        self.assertEqual(len(selected), 4)
        self.assertIn(4, indices)
        self.assertEqual(selected[indices.index(4)], documents[4])

    async def test_endpoint_indices_are_mapped_to_original_candidates(self):
        documents = ["d0", "d1", "d2", "d3"]
        with (
            patch.object(SERVER, "RERANK_CANDIDATE_LIMIT", 2),
            patch.object(SERVER, "RERANK_TOP_N", 2),
            patch.object(SERVER.httpx, "AsyncClient", _FakeAsyncClient),
        ):
            results = await SERVER.qwen_rerank(
                query="question",
                documents=documents,
            )

        self.assertEqual(_FakeAsyncClient.payload["documents"], documents[:2])
        self.assertEqual(
            results,
            [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.8},
            ],
        )


if __name__ == "__main__":
    unittest.main()
