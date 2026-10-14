"""An incompatible build must never overwrite or relabel an existing index."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rag-anything-experiments" / "rag_scripts"))
from index_profiles import chunks_only_marker, load_chunks_only_profile, validate_build_profile


class RawBuildProfileTests(unittest.TestCase):
    def test_empty_storage_accepts_raw_but_unmarked_existing_graph_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            validate_build_profile(tmp, chunks_only=True, raw_modal=True)
            existing = Path(tmp) / "kv_store_doc_status.json"
            existing.write_text('{"existing":"do not overwrite"}')
            with self.assertRaisesRegex(RuntimeError, "fresh storage"):
                validate_build_profile(tmp, chunks_only=True, raw_modal=True)
            self.assertEqual(existing.read_text(), '{"existing":"do not overwrite"}')

    def test_generated_and_raw_indexes_cannot_be_mixed_in_either_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "chunks_only_index.json"
            for raw in (False, True):
                with self.subTest(raw=raw):
                    payload = chunks_only_marker(raw)
                    marker.write_text(json.dumps(payload))
                    self.assertEqual(load_chunks_only_profile(tmp), "raw" if raw else "generated")
                    validate_build_profile(tmp, chunks_only=True, raw_modal=raw)
                    with self.assertRaisesRegex(RuntimeError, "profile differs"):
                        validate_build_profile(tmp, chunks_only=True, raw_modal=not raw)
                    with self.assertRaisesRegex(RuntimeError, "chunks-only index"):
                        validate_build_profile(tmp, chunks_only=False, raw_modal=False)
                    self.assertEqual(json.loads(marker.read_text()), payload)

    def test_unknown_or_corrupted_markers_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks_only_index.json"
            for payload in (
                {"schema": 2, "mode": "chunks_only", "query_mode": "naive"},
                {"schema": True, "mode": "chunks_only", "query_mode": "naive"},
                {**chunks_only_marker(True), "query_mode": "mix"},
                {**chunks_only_marker(True), "modal_description_mode": "unknown"},
                {**chunks_only_marker(True), "extra": 1},
                {**chunks_only_marker(True), "source_identity_schema": 2},
                {**chunks_only_marker(True), "source_identity_schema": True},
                [],
            ):
                path.write_text(json.dumps(payload))
                with self.subTest(payload=payload), self.assertRaises(RuntimeError):
                    load_chunks_only_profile(tmp)
            path.write_text("broken json")
            with self.assertRaises(json.JSONDecodeError):
                load_chunks_only_profile(tmp)

    def test_legacy_raw_can_be_read_but_cannot_be_extended(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "chunks_only_index.json"
            payload = {**chunks_only_marker(), "modal_description_mode": "raw"}
            marker.write_text(json.dumps(payload))
            self.assertEqual(load_chunks_only_profile(tmp), "raw")
            with self.assertRaisesRegex(RuntimeError, "source identity format differs"):
                validate_build_profile(tmp, chunks_only=True, raw_modal=True)
            self.assertEqual(json.loads(marker.read_text()), payload)


if __name__ == "__main__":
    unittest.main()
