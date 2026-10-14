import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from raganything.config import RAGAnythingConfig
from raganything.processor import ProcessorMixin


class MemoryStore:
    def __init__(self):
        self.data = {}

    async def get_by_id(self, key):
        return self.data.get(key)

    async def upsert(self, data):
        self.data.update(data)

    async def get_by_ids(self, keys):
        return [self.data.get(key) for key in keys]

    async def index_done_callback(self):
        pass


class RawHarness(ProcessorMixin):
    def __init__(self, raw=True, chunks_only=True):
        self.config = RAGAnythingConfig(
            raw_modal_indexing=raw, context_window=1, max_context_tokens=1000,
        )
        self._chunks_only_index = chunks_only
        self.logger = logging.getLogger("raw-modal-test")
        self.lightrag = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=list, decode="".join),
            doc_status=MemoryStore(), text_chunks=MemoryStore(),
            chunks_vdb=MemoryStore(), full_docs=MemoryStore(), max_parallel_insert=2,
            chunking_func=lambda _tokenizer, content, *_args: [{"content": content, "tokens": len(content)}],
            chunk_overlap_token_size=15, chunk_token_size=300,
            _insert_done=AsyncMock(),
        )
        forbidden = AsyncMock(side_effect=AssertionError("generation was called"))
        self.modal_processors = {
            kind: SimpleNamespace(generate_description_only=forbidden)
            for kind in ("image", "table", "equation")
        }
        self._store_multimodal_main_entities = forbidden
        self._batch_extract_entities_lightrag_style_type_aware = forbidden
        self._batch_merge_lightrag_style_type_aware = forbidden

    async def _ensure_lightrag_initialized(self):
        return {"success": True}


class RawModalIndexingTests(unittest.IsolatedAsyncioTestCase):
    async def test_raw_insert_keeps_every_modal_item_without_generation(self):
        processor = RawHarness()
        source = [
            {"type": "text", "text": "Valve opens at 12 kPa.", "page_idx": 0},
            {"type": "image", "img_path": "/source/panel.png", "page_idx": 0},
            {"type": "image", "img_path": "/source/panel.png", "page_idx": 0},
            {"type": "image", "img_path": "/source/chart.png", "page_idx": 1,
             "image_caption": "Pressure chart", "image_footnote": None},
            {"type": "table", "page_idx": 0, "table_caption": "Flow",
             "table_body": "<table><tr><td>Flow</td><td>3 m³/s</td></tr></table>"},
            {"type": "equation", "latex": "P=F/A", "page_idx": 1},
            {"type": "custom", "content": "Actual source payload", "page_idx": 1},
            {"type": "text", "text": "Unrelated distant page", "page_idx": 9},
        ]

        with patch("raganything.processor.insert_text_content", new_callable=AsyncMock) as legacy_text:
            await processor.insert_content_list(source, file_path="source.pdf", doc_id="doc-1")
            legacy_text.assert_not_awaited()

        modal = {key: chunk for key, chunk in processor.lightrag.chunks_vdb.data.items()
                 if chunk.get("is_multimodal")}
        self.assertEqual(len(modal), 6)
        self.assertEqual(set(modal), {key for key, chunk in processor.lightrag.text_chunks.data.items()
                                     if chunk.get("is_multimodal")})
        images = [chunk for chunk in modal.values() if chunk["original_type"] == "image"]
        self.assertEqual(len(images), 3)
        for chunk in images:
            self.assertIn("Valve opens at 12 kPa.", chunk["content"])
            self.assertNotIn("Unrelated distant page", chunk["content"])
            self.assertEqual(chunk["file_path"], "source.pdf")
            self.assertEqual(chunk["full_doc_id"], "doc-1")
            self.assertTrue(chunk["is_multimodal"])
        self.assertEqual(sum("/source/panel.png" in chunk["content"] for chunk in images), 2)
        self.assertIn("Pressure chart", images[2]["content"])
        table = next(chunk for chunk in modal.values() if chunk["original_type"] == "table")
        equation = next(chunk for chunk in modal.values() if chunk["original_type"] == "equation")
        self.assertIn("3 m³/s", table["content"])
        self.assertIn("P=F/A", equation["content"])
        status = processor.lightrag.doc_status.data["doc-1"]
        self.assertEqual(status["chunks_count"], 7)
        self.assertEqual(len(set(status["chunks_list"])), 7)
        self.assertTrue(status["multimodal_processed"])
        processor.modal_processors["image"].generate_description_only.assert_not_awaited()
        self.assertEqual(processor.lightrag._insert_done.await_count, 2)

    async def test_raw_mode_rejects_graph_index_before_any_insertion(self):
        processor = RawHarness(chunks_only=False)
        with patch("raganything.processor.insert_text_content", new_callable=AsyncMock) as text_insert:
            with self.assertRaisesRegex(RuntimeError, "requires chunks-only"):
                await processor.insert_content_list(
                    [{"type": "text", "text": "Text"}], doc_id="doc-1",
                )
            text_insert.assert_not_awaited()
        self.assertFalse(processor.lightrag.text_chunks.data)

    async def test_raw_storage_failure_does_not_fall_back_to_generation(self):
        processor = RawHarness()
        processor.lightrag.doc_status.data["doc-1"] = {"status": "processed", "chunks_count": 0}
        processor.lightrag.chunks_vdb.upsert = AsyncMock(side_effect=OSError("disk failed"))
        with self.assertRaisesRegex(OSError, "disk failed"):
            await processor._process_multimodal_content(
                [{"type": "image", "img_path": "/source/panel.png"}], "source.pdf", "doc-1",
            )
        processor.modal_processors["image"].generate_description_only.assert_not_awaited()

    async def test_nearby_context_is_bounded_and_never_reused_across_documents(self):
        processor = RawHarness()
        processor.config.max_context_tokens = 40
        source = [
            {"type": "text", "text": "Adjacent longer text " * 50, "page_idx": 0},
            {"type": "text", "text": "Nearby actual source " * 50, "page_idx": 1},
            {"type": "image", "img_path": "/source/panel.png", "page_idx": 1},
        ]
        processor._prepare_raw_modal_context(source, "doc-1")
        self.assertEqual(len(processor._raw_modal_page_context[1]), 40)
        self.assertIn("Nearby actual source", processor._raw_modal_page_context[1])
        processor.lightrag.doc_status.data["doc-2"] = {"status": "processed", "chunks_count": 0}
        await processor._process_multimodal_content_batch_type_aware([source[2]], "second.pdf", "doc-2")
        chunk = next(iter(processor.lightrag.chunks_vdb.data.values()))
        self.assertNotIn("Nearby actual source", chunk["content"])

    async def test_default_mode_still_uses_image_description_processor(self):
        processor = RawHarness(raw=False)
        processor.lightrag.doc_status.data["doc-1"] = {"status": "processed", "chunks_count": 0}
        generation = AsyncMock(return_value=("Generated image description", {
            "entity_name": "Generated entity", "entity_type": "image",
        }))
        processor.modal_processors["image"].generate_description_only = generation
        await processor._process_multimodal_content_batch_type_aware(
            [{"type": "image", "img_path": "/source/panel.png"}], "source.pdf", "doc-1",
        )
        generation.assert_awaited_once()
        self.assertIn("Generated image description", next(iter(processor.lightrag.chunks_vdb.data.values()))["content"])


if __name__ == "__main__":
    unittest.main()
