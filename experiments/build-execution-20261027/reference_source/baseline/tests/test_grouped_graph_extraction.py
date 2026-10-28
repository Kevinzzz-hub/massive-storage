import asyncio
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

from lightrag.operate import extract_entities
from lightrag.utils import merge_source_ids

PATH = Path(__file__).resolve().parents[1] / "rag-anything-experiments/rag_scripts/grouped_graph_extraction.py"
spec = importlib.util.spec_from_file_location("grouped_test_module", PATH)
grouped = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grouped)


class Tokenizer:
    def encode(self, value):
        return list(value.split())


OUTPUT = (
    "entity<|#|>Alice<|#|>Person<|#|>Alice reads the report.\n"
    "entity<|#|>Report<|#|>Artifact<|#|>The report is a document.\n"
    "relation<|#|>Alice<|#|>Report<|#|>reading<|#|>Alice reads Report.\n"
    "<|COMPLETE|>"
)


class FakeRag:
    def __init__(self, incomplete=False):
        self.tokenizer = Tokenizer()
        self.llm_response_cache = None
        self.text_chunks = None
        self.calls = []
        self.incomplete = incomplete

    async def model(self, prompt, **kwargs):
        self.calls.append(prompt)
        return OUTPUT.replace("<|COMPLETE|>", "") if self.incomplete and len(self.calls) == 1 else OUTPUT

    def _build_global_config(self):
        return dict(llm_model_func=self.model, addon_params={},
                    entity_extract_max_gleaning=0, llm_model_max_async=1)

    async def _process_extract_entities(self, chunk, pipeline_status=None, pipeline_status_lock=None):
        return await extract_entities(chunk, self._build_global_config(),
                                      pipeline_status, pipeline_status_lock)


def chunks(n=4):
    return {"chunk-" + str(i): dict(content="Alice reads Report " + str(i), tokens=4,
            full_doc_id="doc-a", file_path="a.pdf", chunk_order_index=i)
            for i in range(n)}


class GroupTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_parser_maps_to_original_ids_without_weight_multiplication(self):
        rag = FakeRag()
        original = chunks()
        before = deepcopy(original)
        profile, stats = grouped.enable_grouped_extraction(rag)
        result = await rag._process_extract_entities(original)
        self.assertEqual(original, before)
        self.assertEqual(len(rag.calls), 1)
        self.assertEqual(stats["successful_groups"], 1)
        self.assertFalse(profile["byte_equivalence_claim"])
        nodes, edges = result[0]
        for records in nodes.values():
            self.assertEqual(set(merge_source_ids([], [r["source_id"] for r in records])), set(original))
        self.assertTrue(edges)
        for records in edges.values():
            self.assertEqual({r["source_id"] for r in records}, set(original))
            self.assertAlmostEqual(sum(r["weight"] for r in records), 1.0)
        self.assertFalse(any("extract-group" in r["source_id"] for rows in nodes.values() for r in rows))

    async def test_incomplete_group_falls_back_and_counts_all_extra_work(self):
        rag = FakeRag(incomplete=True)
        _, stats = grouped.enable_grouped_extraction(rag)
        result = await rag._process_extract_entities(chunks(3))
        self.assertEqual(len(rag.calls), 4)
        self.assertEqual(len(result), 3)
        self.assertEqual(stats["fallback_groups"], 1)
        self.assertEqual(stats["fallback_chunks"], 3)

    async def test_single_chunk_uses_original_path(self):
        rag = FakeRag()
        _, stats = grouped.enable_grouped_extraction(rag)
        result = await rag._process_extract_entities(chunks(1))
        self.assertEqual(len(rag.calls), 1)
        self.assertEqual(stats["grouped_units"], 0)
        self.assertEqual(len(result), 1)

    async def test_sources_and_order_gaps_are_never_grouped(self):
        original = chunks(5)
        original["chunk-2"]["full_doc_id"] = "doc-b"
        original["chunk-3"]["file_path"] = "different.pdf"
        original["chunk-4"]["chunk_order_index"] = 10
        plans = grouped.plan_groups(original, Tokenizer())
        for plan in plans:
            self.assertEqual(len({r["full_doc_id"] for _, r in plan}), 1)
            self.assertEqual(len({r["file_path"] for _, r in plan}), 1)
            for left, right in zip(plan, plan[1:]):
                self.assertEqual(right[1]["chunk_order_index"], left[1]["chunk_order_index"] + 1)

    async def test_missing_identity_rejected_before_model(self):
        rag = FakeRag()
        grouped.enable_grouped_extraction(rag)
        data = chunks()
        del data["chunk-1"]["full_doc_id"]
        with self.assertRaises(ValueError):
            await rag._process_extract_entities(data)
        self.assertEqual(rag.calls, [])

    async def test_token_bound_and_multimodal_boundary(self):
        data = chunks(3)
        data["chunk-1"]["content"] = "word " * 290
        data["chunk-2"]["is_multimodal"] = True
        plans = grouped.plan_groups(data, Tokenizer(), max_tokens=300)
        for plan in plans:
            if len(plan) > 1:
                self.assertLessEqual(len(Tokenizer().encode("\n\n".join(r["content"] for _, r in plan))), 300)
                self.assertFalse(any(r.get("is_multimodal") for _, r in plan))

    async def test_double_install_and_invalid_limits_rejected(self):
        rag = FakeRag()
        grouped.enable_grouped_extraction(rag)
        with self.assertRaises(RuntimeError):
            grouped.enable_grouped_extraction(rag)
        for limits in [(1, 1200), (4, 1)]:
            with self.assertRaises(ValueError):
                grouped.plan_groups({}, Tokenizer(), *limits)
