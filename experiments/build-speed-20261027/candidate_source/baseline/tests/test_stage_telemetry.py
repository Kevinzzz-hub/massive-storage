import asyncio
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from raganything.processor import ProcessorMixin
from raganything.query import QueryMixin
from raganything.telemetry import StageTelemetry


class Events(logging.Handler):
    def __init__(self):
        super().__init__()
        self.items = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("{"):
            self.items.append(json.loads(message))


def logger_with_events():
    logger = logging.getLogger("test.rag.telemetry." + str(id(object())))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = Events()
    logger.addHandler(handler)
    return logger, handler.items


class StubLightRAG:
    max_parallel_insert = 2

    def __init__(self):
        self.doc_status = SimpleNamespace(get_by_id=self.get_by_id)

    async def get_by_id(self, _):
        return None

    async def aquery(self, _query, param=None, system_prompt=None):
        return "retrieved prompt"


class StubProcessor(ProcessorMixin):
    def __init__(self, bad_fallback=False):
        self.logger, self.events = logger_with_events()
        self.lightrag = StubLightRAG()
        self.config = SimpleNamespace(deterministic_table_indexing=False)
        self.modal_processors = {}
        self.bad_fallback = bad_fallback

    def _get_file_reference(self, path):
        return path

    def _build_modal_fallback(self, item, content_type, index):
        if self.bad_fallback:
            raise RuntimeError("fallback failed")
        return "fallback", {"entity_name": "fallback"}

    def _convert_to_lightrag_chunks_type_aware(self, items, *_):
        return {str(i): item for i, item in enumerate(items)}

    async def _store_chunks_to_lightrag_storage_type_aware(self, _):
        pass

    async def _store_multimodal_main_entities(self, *_):
        pass

    async def _batch_extract_entities_lightrag_style_type_aware(self, chunks):
        return chunks

    async def _batch_add_belongs_to_relations_type_aware(self, chunks, _):
        return chunks

    async def _batch_merge_lightrag_style_type_aware(self, *_):
        pass

    async def _update_doc_status_with_chunks_type_aware(self, *_):
        pass

    async def _ensure_lightrag_initialized(self):
        pass

    async def _mark_multimodal_processing_complete(self, *_):
        pass


class FakeModal:
    async def generate_description_only(self, modal_content, **_):
        if modal_content["page_idx"] == 1:
            raise RuntimeError("description failed")
        return "description", {"entity_name": "ok"}


class StubQuery(QueryMixin):
    def __init__(self, preflight=None):
        self.logger, self.events = logger_with_events()
        self.lightrag = StubLightRAG()
        self.vision_model_func = self.generate
        self.preflight = preflight

    async def _ensure_lightrag_initialized(self):
        pass

    def _find_deterministic_preflight_answer(self, *_args, **_kwargs):
        return self.preflight

    def _augment_prompt_with_structured_evidence(self, prompt, *_args, **_kwargs):
        return prompt, False

    async def _process_image_paths_for_vlm(self, prompt, **_):
        return prompt, False

    async def generate(self, _prompt, **_):
        return "answer"


class TelemetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_modality_fallback_count_and_stages(self):
        stub = StubProcessor()
        with patch("raganything.processor.get_processor_for_type", return_value=FakeModal()):
            stats = await stub._process_multimodal_content_batch_type_aware(
                [{"type": "image", "page_idx": 0}, {"type": "image", "page_idx": 1}],
                "doc", "id")
        self.assertEqual(stats, {"input_count": 2, "success_count": 2,
                                 "failed_count": 0, "fallback_count": 1})
        stages = {event["stage"] for event in stub.events}
        self.assertTrue({"modality_description", "modality_chunk_storage",
                         "modality_main_entities", "modality_entity_relation_extraction",
                         "modality_merge", "document_status"} <= stages)
        self.assertTrue(all("duration_ms" in event for event in stub.events
                            if event["stage"] in stages - {"modality_description_result"}))

    async def test_partial_modality_failure_is_visible(self):
        stub = StubProcessor(bad_fallback=True)
        with patch("raganything.processor.get_processor_for_type", return_value=FakeModal()):
            stats = await stub._process_multimodal_content_batch_type_aware(
                [{"type": "image", "page_idx": 0}, {"type": "image", "page_idx": 1}],
                "doc", "id")
        self.assertEqual((stats["success_count"], stats["failed_count"]), (1, 1))
        result = next(e for e in stub.events if e["stage"] == "modality_description_result")
        self.assertEqual(result["status"], "partial")

    async def test_document_completion_reports_partial(self):
        stub = StubProcessor(bad_fallback=True)
        with patch("raganything.processor.get_processor_for_type", return_value=FakeModal()):
            stats = await stub._process_multimodal_content(
                [{"type": "image", "page_idx": 0}, {"type": "image", "page_idx": 1}],
                "doc", "id")
        self.assertEqual(stats["failed_count"], 1)
        completion = next(e for e in stub.events if e["stage"] == "modality_complete")
        self.assertEqual(completion["status"], "partial")
        self.assertEqual(completion["input_count"], 2)

    async def test_individual_fallback_counts_each_item_once(self):
        stub = StubProcessor()

        class IndividualModal:
            async def process_multimodal_content(self, modal_content, **_):
                entity = None if modal_content["page_idx"] == 1 else {"entity_name": "ok"}
                return "description", entity, []

        with patch("raganything.processor.get_processor_for_type",
                   return_value=IndividualModal()):
            stats = await stub._process_multimodal_content_individual(
                [{"type": "image", "page_idx": 0},
                 {"type": "image", "page_idx": 1}], "doc", "id")
        self.assertEqual((stats["success_count"], stats["failed_count"]), (1, 1))
        self.assertEqual(stats["success_count"] + stats["failed_count"],
                         stats["input_count"])

    async def test_whole_batch_fallback_distinguishes_attempts_from_success(self):
        stub = StubProcessor()
        with patch.object(stub, "_process_multimodal_content_batch_type_aware",
                          new=AsyncMock(side_effect=RuntimeError("batch failed"))), \
             patch.object(stub, "_process_multimodal_content_individual",
                          new=AsyncMock(return_value={
                              "input_count": 2, "success_count": 1,
                              "failed_count": 1, "fallback_count": 0})):
            stats = await stub._process_multimodal_content(
                [{"type": "image"}, {"type": "image"}], "doc", "id")
        self.assertEqual(stats["fallback_count"], 1)
        completion = next(e for e in stub.events if e["stage"] == "modality_complete")
        self.assertEqual(completion["fallback_attempted_count"], 2)
        self.assertEqual(completion["fallback_failed_count"], 1)
        self.assertEqual(completion["fallback_count"], 1)

    async def test_query_routes_and_safe_fields(self):
        quick = StubQuery(preflight="direct")
        self.assertEqual(await quick.aquery_vlm_enhanced("secret question"), "direct")
        self.assertEqual(next(e for e in quick.events if e["stage"] == "route")["route"],
                         "deterministic_preflight")
        full = StubQuery()
        self.assertEqual(await full.aquery_vlm_enhanced("secret question"), "answer")
        stages = {e["stage"] for e in full.events}
        self.assertTrue({"deterministic_preflight", "retrieval", "structured_supplement",
                         "image_processing", "generation", "route"} <= stages)
        self.assertEqual(next(e for e in full.events if e["stage"] == "retrieval")["includes"],
                         "rerank")
        self.assertNotIn("secret question", json.dumps(full.events))

    async def test_query_exception_records_error(self):
        query = StubQuery()
        async def broken(*_args, **_kwargs):
            raise RuntimeError("failed")
        query.lightrag.aquery = broken
        with self.assertRaises(RuntimeError):
            await query.aquery_vlm_enhanced("secret question")
        retrieval = next(e for e in query.events if e["stage"] == "retrieval")
        self.assertEqual(retrieval["status"], "error")
        self.assertGreaterEqual(retrieval["duration_ms"], 0)


if __name__ == "__main__":
    unittest.main()