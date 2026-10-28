import io
import asyncio
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image
import urllib.error

from local_services.cloud_generation import CloudGeneration
from scripts import bailian_api as api
from raganything.query import QueryMixin


class FakeOpener:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def open(self, request, timeout):
        self.calls.append(json.loads(request.data))
        if self.fail:
            raise urllib.error.URLError("private transport detail")
        return io.BytesIO(json.dumps({
            "model": api.MODEL,
            "choices": [{"message": {"content": "Supported answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25},
        }).encode())


class CloudGenerationTests(unittest.TestCase):
    def client(self, directory, opener):
        client = CloudGeneration(directory, lambda: {
            "base_url": api.LEGACY_BASE_URL, "model": api.MODEL, "api_key": "mock-key"
        }, opener, output_cap=64)
        client.records_dir = Path(directory) / "records"
        return client

    def test_actual_usage_replaces_reservation_and_total_output_is_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener = FakeOpener()
            client = self.client(tmp, opener)
            with patch.dict(os.environ, {}, clear=False):
                self.assertEqual(client.complete([{"role": "user", "content": "Question"}]), "Supported answer")
            payload = opener.calls[0]
            self.assertEqual(payload["max_completion_tokens"], 64)
            self.assertNotIn("max_tokens", payload)
            ledger = json.loads(client.budget_path.read_text())
            self.assertEqual(ledger["charged_or_reserved_micro_rmb"], 15*12+10*36)

    def test_image_resolution_limit_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener = FakeOpener()
            client = self.client(tmp, opener)
            client.complete([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,mock"}}
            ]}])
            payload = opener.calls[0]
            self.assertFalse(payload["vl_high_resolution_images"])
            self.assertEqual(payload["messages"][-1]["content"][0]["max_pixels"], 2621440)

    def test_budget_exhaustion_sends_no_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener = FakeOpener()
            client = self.client(tmp, opener)
            api.write_private_json(client.budget_path, {
                "limit_micro_rmb": 10_000_000,
                "charged_or_reserved_micro_rmb": 9_999_999,
                "events": [],
            })
            with self.assertRaisesRegex(ValueError, "no request sent"):
                client.complete([{"role": "user", "content": "Question"}])
            self.assertEqual(opener.calls, [])

    def test_ledger_cannot_raise_limit_beyond_user_authorization(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener = FakeOpener()
            client = self.client(tmp, opener)
            api.write_private_json(client.budget_path, {
                "limit_micro_rmb": 60_000_001,
                "charged_or_reserved_micro_rmb": 0,
                "events": [],
            })
            with self.assertRaisesRegex(ValueError, "authorized RMB 60"):
                client.complete([{"role": "user", "content": "Question"}])
            self.assertEqual(opener.calls, [])

    def test_unknown_network_cost_keeps_reservation_and_never_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            opener = FakeOpener(fail=True)
            client = self.client(tmp, opener)
            with self.assertRaisesRegex(ValueError, "no automatic retry") as caught:
                client.complete([{"role": "user", "content": "Question"}])
            self.assertNotIn("private transport detail", str(caught.exception))
            self.assertEqual(len(opener.calls), 1)
            ledger = json.loads(client.budget_path.read_text())
            self.assertGreater(ledger["charged_or_reserved_micro_rmb"], 0)
            self.assertEqual(ledger["events"][0]["state"], "error_cost_unknown")


class VisualPageTextTests(unittest.TestCase):
    def test_visual_page_keeps_qualifier_missing_from_top_text_pages(self):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        raw = [{"file_ref": "report.pdf", "page_idx": n,
                "raw_text": "Background market overview. " * 15, "score": 20-n}
               for n in range(8)]
        visual_page = {"file_ref": "report.pdf", "page_idx": 12,
                       "raw_text": "Only a few homes used the product in this region. " * 8}
        visual = {**visual_page, "score": 80, "caption": "",
                  "content_type": "image", "image_path": "", "nearby_text": "", "table_text": "", "table_body": ""}
        mixin._rank_structured_evidence = lambda *_: [visual]
        mixin._rank_raw_text_evidence = lambda *_: raw
        mixin._load_structured_evidence_index = lambda: {"text_candidates": raw+[visual_page]}
        with patch.dict(os.environ, {
            "QUERY_RELEVANT_TEXT_WINDOWS": "true",
            "QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES": "true",
            "QUERY_RAW_TEXT_MAX_PAGES": "8",
            "QUERY_RAW_TEXT_MAX_CHARS": "24000",
        }):
            prompt, _ = mixin._augment_prompt_with_structured_evidence("", "How widely were homes using the product?", max_chars=34000)
        self.assertIn("Raw text source: report.pdf, page 13", prompt)
        self.assertIn("Only a few homes", prompt)


class SourceContinuationTests(unittest.TestCase):
    def test_object_naming_omits_generated_graph_claims_keeps_original_context(self):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        raw = {"file_ref": "scene.pdf", "page_idx": 2, "score": 30,
               "raw_text": "Nighttime municipal machinery photo taken in December."}
        visual = {**raw, "score": 80, "content_type": "image", "caption": "Municipal machinery photo",
                  "image_path": "", "nearby_text": "", "table_text": "", "table_body": ""}
        mixin._rank_structured_evidence = lambda *_: [visual]
        mixin._rank_raw_text_evidence = lambda *_: [raw]
        with patch.dict(os.environ, {
            "QUERY_OBJECT_RAW_SOURCE_ONLY": "true",
            "QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE": "false",
            "QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES": "false",
        }):
            prompt, _ = mixin._augment_prompt_with_structured_evidence(
                "Knowledge graph: unsupported machine identity.", "Which machinery is pictured?"
            )
        self.assertNotIn("unsupported machine identity", prompt)
        self.assertIn("Nighttime municipal machinery photo", prompt)
        self.assertIn("Source: scene.pdf, page 3", prompt)

    def test_spike_comparison_discards_generated_group_mixing(self):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        raw = {"file_ref": "trial.pdf", "page_idx": 0, "score": 30,
               "raw_text": "High-spike condition: partial image. Low-spike condition: no image."}
        mixin._rank_structured_evidence = lambda *_: []
        mixin._rank_raw_text_evidence = lambda *_: [raw]
        with patch.dict(os.environ, {
            "QUERY_EXPERIMENT_RAW_SOURCE_ONLY": "true",
            "QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE": "false",
            "QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES": "false",
        }):
            prompt, _ = mixin._augment_prompt_with_structured_evidence(
                "Knowledge graph: complete images under every condition.",
                "How do images differ under varying spike conditions?"
            )
        self.assertNotIn("complete images under every condition", prompt)
        self.assertIn("High-spike condition: partial image", prompt)
        self.assertIn("Low-spike condition: no image", prompt)
        self.assertIn("Compare the named conditions separately", prompt)

    def test_demand_explanation_uses_raw_causes_and_applications(self):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        raw = {"file_ref": "market.pdf", "page_idx": 0, "score": 30,
               "raw_text": "Disasters increased housing demand. Only a few prototype apartments use it locally."}
        mixin._rank_structured_evidence = lambda *_: []
        mixin._rank_raw_text_evidence = lambda *_: [raw]
        with patch.dict(os.environ, {
            "QUERY_CAUSE_RAW_SOURCE_ONLY": "true",
            "QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE": "false",
            "QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES": "false",
        }):
            prompt, _ = mixin._augment_prompt_with_structured_evidence(
                "Knowledge graph: widely adopted in every market.",
                "What drives interest in this product and how is it used locally?"
            )
        self.assertNotIn("widely adopted in every market", prompt)
        self.assertIn("Disasters increased housing demand", prompt)
        self.assertIn("few prototype apartments", prompt)
        self.assertIn("Identify every source-explicit demand driver", prompt)

    def test_condition_on_following_page_enters_bounded_evidence(self):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        page = {"file_ref": "trial.pdf", "page_idx": 0, "score": 30,
                "raw_text": "The high-dose condition yields a clear ridge image."}
        following = {"file_ref": "trial.pdf", "page_idx": 1,
                     "raw_text": "The low-dose condition yields no image."}
        mixin._rank_structured_evidence = lambda *_: []
        mixin._rank_raw_text_evidence = lambda *_: [page]
        mixin._load_structured_evidence_index = lambda: {"text_candidates": [page, following]}
        with patch.dict(os.environ, {
            "QUERY_RELEVANT_TEXT_WINDOWS": "true",
            "QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE": "true",
            "QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES": "false",
        }):
            prompt, _ = mixin._augment_prompt_with_structured_evidence("", "How do high-dose and low-dose images differ?")
        self.assertIn("page 1-2", prompt)
        self.assertIn("clear ridge image", prompt)
        self.assertIn("no image", prompt)

    def test_package_relative_original_image_is_restored_before_processing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mineru-parsed"
            image = root / "demo/auto/images/source.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (60, 40), "white").save(image)
            mixin = QueryMixin()
            mixin.logger = logging.getLogger(__name__)
            mixin.config = SimpleNamespace(parser_output_dir=str(root))
            with patch.dict(os.environ, {"QUERY_RESTORE_RETRIEVED_IMAGE_PATHS": "true"}):
                prompt, count = asyncio.run(mixin._process_image_paths_for_vlm(
                    "Image Path: mineru-parsed/demo/auto/images/source.png",
                    strip_generated_modal_analysis=False, max_images=1,
                ))
            self.assertEqual(count, 1)
            self.assertIn(str(image.resolve()), prompt)
            self.assertIn("[VLM_IMAGE_1]", prompt)


if __name__ == "__main__":
    unittest.main()
