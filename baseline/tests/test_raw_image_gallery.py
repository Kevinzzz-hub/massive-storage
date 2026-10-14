import asyncio
import gzip
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from raganything.query import QueryMixin, _STRUCTURED_EVIDENCE_CACHE_VERSION


class RawImageGalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parsed = self.root / "parsed"
        self.parsed.mkdir()
        self.storage = self.root / "storage"
        self.q = self.mixin()
        self.env = patch.dict(os.environ, {
            "BUILD_RAW_EVIDENCE_ONLY": "0", "QUERY_RAW_IMAGE_GALLERY": "false",
            "QUERY_STRUCTURED_EVIDENCE_CACHE": "true", "QUERY_RAW_GALLERY_MAX_IMAGES": "4",
            "QUERY_SCOPE_VISUAL_EVIDENCE": "false", "QUERY_EXPAND_VISUAL_EVIDENCE": "false",
            "QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES": "false", "QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE": "false",
            "QUERY_RELEVANT_TEXT_WINDOWS": "true", "QUERY_RAW_TEXT_MIN_SCORE": "10",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def mixin(self, raw=False):
        q = QueryMixin()
        q.logger = logging.getLogger(__name__)
        q.config = SimpleNamespace(parser_output_dir=str(self.parsed),
                                   working_dir=str(self.storage), raw_modal_indexing=raw)
        q.vision_model_func = Mock(side_effect=AssertionError("Index creation must not call a VLM"))
        q.llm_model_func = Mock(side_effect=AssertionError("Index creation must not call an LLM"))
        return q

    def image(self, name, page=0, caption=None, **fields):
        path = self.parsed / f"{name}.png"
        Image.new("RGB", (80, 60), "navy").save(path)
        item = {"type": "image", "page_idx": page, "img_path": str(path), **fields}
        if caption is not None:
            item["image_caption"] = caption
        return item

    def document(self, name, items):
        (self.parsed / f"{name}_content_list.json").write_text(json.dumps(items), encoding="utf-8")

    def sources(self, *rows):
        self.q._current_retrieved_sources = list(rows)

    def test_uncaptioned_image_and_pure_image_page_are_registered_without_models(self):
        item = self.image("unlabeled", page=7, bbox=[0, 2, 50, 60])
        self.document("source", [item])
        index = self.q._load_structured_evidence_index()
        self.assertEqual(index["candidates"], [])
        self.assertEqual(len(index["image_gallery"]), 1)
        gallery = index["image_gallery"][0]
        self.assertEqual((gallery["file_ref"], gallery["page_idx"], gallery["item_index"]), ("source.pdf", 7, 0))
        self.assertEqual(gallery["bbox"], item["bbox"])
        self.assertEqual(gallery["resolved_image_path"], item["img_path"])
        self.assertEqual(index["source_pages"][0]["page_idx"], 7)
        self.q.vision_model_func.assert_not_called()
        self.q.llm_model_func.assert_not_called()

    def test_img_caption_alias_remains_searchable_and_table_crops_are_registered(self):
        item = self.image("alias", img_caption="Pressure variation in gravel")
        table = self.image("table", page=1)
        table.update(type="table", table_body="<table><tr><td>pressure</td><td>4</td></tr></table>")
        self.document("source", [item, table])
        index = self.q._load_structured_evidence_index()
        self.assertEqual(index["image_gallery"][0]["caption"], "Pressure variation in gravel")
        self.assertEqual(len(index["image_gallery"]), 2)
        self.assertEqual(index["candidates"][1]["table_body"], table["table_body"])

    def test_null_captions_do_not_drop_images_or_break_index_creation(self):
        item = self.image("null-caption", page=2, image_caption=None)
        table = {"type": "table", "page_idx": 3, "table_caption": None, "table_body": "raw table values"}
        self.document("actual", [item, table])
        index = self.q._load_structured_evidence_index()
        self.assertEqual(index["image_gallery"][0]["caption"], "")
        self.assertEqual(index["image_gallery"][0]["page_idx"], 2)
        self.assertEqual(len(index["candidates"]), 1)

    def test_actual_source_isolation_does_not_use_reference_ids_or_lexical_wrong_source(self):
        a = self.image("a")
        b = self.image("b")
        self.document("actual", [a])
        self.document("other", [b])
        self.sources({"file_ref": "actual.pdf", "reference_id": "other.pdf"})
        wrong_text = [{"file_ref": "other.pdf", "page_idx": 0, "score": 1000, "raw_text": "matching query"}]
        selected, documents = self.q._select_raw_image_gallery("[1] other.pdf", wrong_text)
        self.assertEqual(documents, {"actual.pdf"})
        self.assertEqual([row["image_path"] for row in selected], [a["img_path"]])
        self.sources()
        selected, documents = self.q._select_raw_image_gallery("Reference Document List:\n[1] actual.pdf", [])
        self.assertEqual((selected, documents), ([], set()))

    def test_retrieved_page_then_same_source_relevant_page_precedes_document_gallery(self):
        items = [self.image(f"page-{page}", page=page) for page in [0, 3, 5, 8]]
        self.document("actual", items)
        self.sources({"file_ref": "actual.pdf", "page_idx": 5})
        text = [{"file_ref": "actual.pdf", "page_idx": 3, "score": 20}]
        selected, _ = self.q._select_raw_image_gallery("", text, max_images=2)
        self.assertEqual([row["page_idx"] for row in selected], [5, 3])
        self.sources({"file_ref": "actual.pdf"})
        selected, _ = self.q._select_raw_image_gallery("", text, max_images=1)
        self.assertEqual([row["page_idx"] for row in selected], [3])

    def test_gallery_selection_never_resolves_unretrieved_source_assets(self):
        actual, unrelated = self.image("actual"), self.image("unrelated")
        self.document("actual", [actual])
        self.document("other", [unrelated])
        self.q._load_structured_evidence_index()
        self.sources({"file_ref": "actual.pdf"})
        native_resolve = Path.resolve

        def guarded_resolve(path, *args, **kwargs):
            if str(path) == unrelated["img_path"]:
                raise AssertionError("Unretrieved mounted asset must not incur filesystem I/O")
            return native_resolve(path, *args, **kwargs)

        with patch.object(Path, "resolve", autospec=True, side_effect=guarded_resolve):
            for prompt in ("Retrieved text only", f"Image Path: {actual['img_path']}"):
                with self.subTest(prompt=prompt):
                    selected, sources = self.q._select_raw_image_gallery(prompt, [])
                    self.assertEqual(sources, {"actual.pdf"})
                    self.assertEqual([row["image_path"] for row in selected], [actual["img_path"]])

    def test_exact_retrieved_image_path_anchors_captionless_source(self):
        a, b = self.image("a", 0), self.image("b", 2)
        other = self.image("other")
        self.document("actual", [a, b])
        self.document("other", [other])
        selected, documents = self.q._select_raw_image_gallery(f"Image Path: {b['img_path']}", [], max_images=1)
        self.assertEqual(documents, {"actual.pdf"})
        self.assertEqual([row["image_path"] for row in selected], [b["img_path"]])

    def test_shared_image_path_cannot_expand_an_unretrieved_document(self):
        shared = self.image("shared", 0)
        other_a, other_b = self.image("other-a", 1), self.image("other-b", 1)
        self.document("actual", [shared, other_a])
        self.document("unretrieved", [shared, other_b])
        self.sources({"file_ref": "actual.pdf", "page_idx": 0})
        selected, documents = self.q._select_raw_image_gallery(f"Image Path: {shared['img_path']}", [])
        self.assertEqual(documents, {"actual.pdf"})
        self.assertEqual([row["file_ref"] for row in selected], ["actual.pdf", "actual.pdf"])
        self.assertNotIn(other_b["img_path"], [row["image_path"] for row in selected])

    def test_prompt_only_shared_image_path_does_not_guess_a_source(self):
        shared = self.image("shared", 0)
        self.document("a", [shared, self.image("other-a", 1)])
        self.document("b", [shared, self.image("other-b", 1)])
        selected, documents = self.q._select_raw_image_gallery(f"Image Path: {shared['img_path']}", [])
        self.assertEqual((selected, documents), ([], set()))

    def test_missing_and_empty_paths_are_registered_but_do_not_consume_cap(self):
        a, b = self.image("a", 1), self.image("b", 2)
        missing = {"type": "image", "page_idx": 0, "img_path": str(self.parsed / "missing.png")}
        empty = {"type": "image", "page_idx": 0}
        self.document("actual", [missing, empty, a, a, b])
        self.sources({"file_ref": "actual.pdf"})
        self.assertEqual(len(self.q._load_structured_evidence_index()["image_gallery"]), 5)
        with patch.dict(os.environ, {"QUERY_RAW_GALLERY_MAX_IMAGES": "1"}):
            selected, _ = self.q._select_raw_image_gallery("", [], max_images=3)
        self.assertEqual([row["image_path"] for row in selected], [a["img_path"]])
        selected, _ = self.q._select_raw_image_gallery("", [], max_images=2)
        self.assertEqual([row["image_path"] for row in selected], [a["img_path"], b["img_path"]])
        with patch.dict(os.environ, {"QUERY_RAW_GALLERY_MAX_IMAGES": "0"}):
            self.assertEqual(self.q._select_raw_image_gallery("", [])[0], [])

    def test_raw_marker_enables_gallery_and_old_marker_does_not(self):
        self.storage.mkdir()
        marker_path = self.storage / "chunks_only_index.json"
        marker = {"schema": 1, "mode": "chunks_only", "query_mode": "naive"}
        marker_path.write_text(json.dumps(marker), encoding="utf-8")
        self.assertFalse(self.q._raw_image_gallery_enabled())
        marker["modal_description_mode"] = "raw"
        marker_path.write_text(json.dumps(marker), encoding="utf-8")
        self.assertTrue(self.q._raw_image_gallery_enabled())

    def test_old_cache_is_rebuilt_and_new_gallery_survives_reload(self):
        item = self.image("uncaptioned", 4)
        self.document("actual", [item])
        cache = self.q._structured_evidence_cache_path()
        cache.parent.mkdir()
        with gzip.open(cache, "wt", encoding="utf-8") as output:
            json.dump({"version": 1, "parser_output_dir": str(self.parsed.resolve()),
                       "storage_signature": None, "index": {"candidates": []}}, output)
        index = self.q._load_structured_evidence_index()
        self.assertEqual(len(index["image_gallery"]), 1)
        with gzip.open(cache, "rt", encoding="utf-8") as source:
            payload = json.load(source)
        self.assertEqual(payload["version"], _STRUCTURED_EVIDENCE_CACHE_VERSION)
        reloaded = self.mixin()._load_structured_evidence_index()
        self.assertEqual(index["image_gallery"], reloaded["image_gallery"])
        payload["index"].pop("image_gallery")
        with gzip.open(cache, "wt", encoding="utf-8") as output:
            json.dump(payload, output)
        self.assertIsNone(self.mixin()._load_persistent_structured_evidence_index(self.parsed))

    def test_changed_parsed_inputs_invalidate_gallery_even_without_status_change(self):
        self.document("actual", [self.image("a", 0)])
        self.q._load_structured_evidence_index()
        self.document("actual", [self.image("a", 0), self.image("new", 8)])
        reloaded = self.mixin()._load_structured_evidence_index()
        self.assertEqual([row["page_idx"] for row in reloaded["image_gallery"]], [0, 8])

    def test_augmentation_is_raw_only_source_scoped_and_preserves_multievidence_route(self):
        a, b = self.image("a", 0), self.image("b", 1)
        unrelated = self.image("other", caption="Symbols illustration")
        self.document("actual", [a, b])
        self.document("other", [unrelated])
        self.sources({"file_ref": "actual.pdf"})
        prompt, _ = self.q._augment_prompt_with_structured_evidence("Retrieved", "What symbols are visible?")
        self.assertNotIn(a["img_path"], prompt)
        self.q.config.raw_modal_indexing = True
        prompt, single = self.q._augment_prompt_with_structured_evidence("Retrieved", "What symbols are visible?", raw_gallery_max_images=1)
        self.assertIn(a["img_path"], prompt)
        self.assertNotIn(b["img_path"], prompt)
        self.assertNotIn(unrelated["img_path"], prompt)
        self.assertFalse(single)
        self.assertEqual(self.q._current_selected_image_paths, {a["img_path"]})

    def test_table_rows_survive_image_budget_and_missing_asset_has_explicit_note(self):
        table = self.image("table", 0)
        table.update(type="table", table_body="<table><tr><td>Pressure</td><td>4</td></tr></table>")
        self.document("actual", [table])
        self.sources({"file_ref": "actual.pdf"})
        self.q.config.raw_modal_indexing = True
        table_candidate = self.q._load_structured_evidence_index()["candidates"][0]
        self.q._rank_structured_evidence = lambda *_args: [{**table_candidate, "score": 20.0}]
        with patch.dict(os.environ, {"QUERY_RAW_GALLERY_MAX_IMAGES": "0"}):
            prompt, _ = self.q._augment_prompt_with_structured_evidence("Retrieved", "What pressure is recorded?")
        self.assertIn("Pressure | 4", prompt)
        self.assertNotIn(table["img_path"], prompt)
        missing = str(self.parsed / "missing.png")
        text, count = asyncio.run(self.q._process_image_paths_for_vlm(f"Image Path: {missing}"))
        self.assertEqual(count, 0)
        self.assertIn("image asset is unavailable or invalid", text)

    def test_long_caption_does_not_remove_retrieved_image_or_truncate_its_path(self):
        item = self.image("long-caption", caption="Long source caption. " * 300)
        self.document("actual", [item])
        self.sources({"file_ref": "actual.pdf", "page_idx": 0})
        self.q.config.raw_modal_indexing = True
        prompt, _ = self.q._augment_prompt_with_structured_evidence("Retrieved", "Describe the image.", max_chars=1200)
        self.assertIn(f"Image Path: {item['img_path']}", prompt)
        self.assertEqual(self.q._current_selected_image_paths, {item["img_path"]})

    def test_raw_query_uses_one_public_retrieval_and_sends_only_capped_source_images(self):
        a, b = self.image("a", 0), self.image("b", 1)
        unrelated = self.image("other", caption="Symbols illustration")
        self.document("actual", [a, b])
        self.document("other", [unrelated])
        self.q.config.raw_modal_indexing = True
        self.q._ensure_lightrag_initialized = AsyncMock()
        self.q._find_deterministic_preflight_answer = lambda *_a, **_k: ""
        storage = SimpleNamespace(get_by_ids=AsyncMock(return_value=[{"page_idx": 1}]))
        retrieval = AsyncMock(return_value={
            "data": {"chunks": [{"chunk_id": "a", "file_path": "/original/actual.pdf", "reference_id": "other.pdf"}]},
            "llm_response": {"content": "Retrieved source chunks."},
        })
        legacy = AsyncMock(side_effect=AssertionError("Raw query must retrieve only once"))
        self.q.lightrag = SimpleNamespace(aquery_llm=retrieval, aquery=legacy, text_chunks=storage)
        answer = AsyncMock(return_value="The supplied source image shows the symbols.")
        self.q._call_vlm_with_multimodal_content = answer
        result = asyncio.run(self.q.aquery_vlm_enhanced(
            "What symbols are visible?", mode="naive", max_vlm_images=1,
            early_structured_single_image=True,
        ))
        self.assertIn("symbols", result)
        retrieval.assert_awaited_once()
        self.assertTrue(retrieval.call_args.kwargs["param"].only_need_prompt)
        legacy.assert_not_awaited()
        self.assertEqual(self.q._current_retrieved_sources[0]["page_idx"], 1)
        messages = answer.call_args.args[0]
        self.assertEqual(sum(part["type"] == "image_url" for part in messages[1]["content"]), 1)
        text = " ".join(part.get("text", "") for part in messages[1]["content"])
        self.assertIn(b["img_path"], text)
        self.assertNotIn(a["img_path"], text)
        self.assertNotIn(unrelated["img_path"], text)
        self.q.vision_model_func.assert_not_called()


if __name__ == "__main__":
    unittest.main()
