#!/usr/bin/env python3
"""Small offline regression fixtures for compare_execution_indexes.py."""
import base64
import copy
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np

from compare_execution_indexes import compare_indexes, VECTOR_FILES


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False).encode()
    path.write_bytes(gzip.compress(raw, mtime=1) if path.name.endswith(".gz") else raw)


def load_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.name.endswith(".gz") else raw)


def vector_storage(reverse=False):
    rows = [
        {"__id__": "chunk-a", "__created_at__": 100, "content": "alpha",
         "source_id": "source-a", "raw_item": {"created_at": "original-alpha"}},
        {"__id__": "chunk-b", "__created_at__": 100, "content": "beta",
         "source_id": "source-b", "raw_item": {"updated_at": "original-beta"}},
    ]
    matrix = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    for row, vector in zip(rows, matrix):
        row["vector"] = base64.b64encode(zlib.compress(vector.astype(np.float16).tobytes())).decode()
    if reverse:
        rows, matrix = rows[::-1], matrix[::-1]
    return {"embedding_dim": 3, "data": rows, "matrix": base64.b64encode(matrix.tobytes()).decode()}


GRAPH = """<?xml version="1.0"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
<key id="created" for="all" attr.name="created_at" attr.type="long"/>
<key id="source" for="all" attr.name="source_id" attr.type="string"/>
<key id="content" for="all" attr.name="content" attr.type="string"/>
<graph edgedefault="undirected">
<node id="a"><data key="created">100</data><data key="source">source-a</data><data key="content">alpha</data></node>
<node id="b"><data key="created">100</data><data key="source">source-b</data></node>
<edge source="a" target="b"><data key="created">100</data><data key="source">source-a</data></edge>
</graph></graphml>
"""


def fixture(path):
    path.mkdir()
    for name in VECTOR_FILES:
        write_json(path/name, vector_storage())
    chunks = {
        "chunk-a": {"content": "alpha", "source_id": "source-a", "create_time": 100, "update_time": 100,
                    "raw_item": {"created_at": "original", "update_time": "original-time"}},
        "chunk-b": {"content": "beta", "source_id": "source-b", "create_time": 100, "update_time": 100},
    }
    write_json(path/"kv_store_text_chunks.json", chunks)
    write_json(path/"kv_store_full_docs.json", {"doc-a": {"content": "alpha beta", "create_time": 100, "update_time": 100}})
    for name in ("entity_chunks", "relation_chunks", "full_entities", "full_relations"):
        write_json(path/f"kv_store_{name}.json", {"id-a": {"source_id": "source-a", "create_time": 100, "update_time": 100}})
    write_json(path/"kv_store_doc_status.json", {
        "doc-a": {"created_at": "100", "updated_at": "100", "status": "processed", "chunks_list": ["chunk-a", "chunk-b"],
                  "metadata": {"processing_start_time": 100, "processing_end_time": 110,
                               "raw_item": {"created_at": "original", "source_id": "source-a"}}}})
    write_json(path/"structural_source_inventory"/"doc-a.json", {
        "source_items": [{"source_id": "source-a", "created_at": "original", "text": "alpha"},
                         {"source_id": "source-b", "updated_at": "original", "text": "beta"}],
        "modal_items": [{"item_index": 0, "chunk_ids": ["chunk-a"]}]})
    write_json(path/"structural_graph.json", {"schema": 1, "mode": "structural_graph"})
    (path/"graph_chunk_entity_relation.graphml").write_text(GRAPH)
    write_json(path/"structured_evidence_index_v1.json.gz", {
        "version": 1, "parser_output_dir": "/source/parsed",
        "storage_signature": {"size": 123, "mtime_ns": 100},
        "index": {"candidates": [{"source_id": "source-a", "raw_item": {"created_at": "original"}, "content": "alpha"}],
                  "document_frequency": {"alpha": 1}}})


class CompareIndexesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="execution-comparer-")
        self.root = Path(self.temp.name)
        self.reference, self.candidate = self.root/"reference", self.root/"candidate"
        fixture(self.reference)
        shutil.copytree(self.reference, self.candidate)

    def tearDown(self):
        self.temp.cleanup()

    def compare(self):
        return compare_indexes(self.reference, self.candidate)

    def mutate(self, name, function):
        path = self.candidate/name
        value = load_json(path)
        function(value)
        write_json(path, value)

    def test_identical(self):
        report = self.compare()
        self.assertTrue(report["passed"])
        self.assertEqual(report["strict_file_bytes_identical_rate"], 1)
        stats = report["files"]["vdb_chunks.json"]["matrix_float32"]
        self.assertEqual(stats["strict_byte_identical_rate"], 1)
        self.assertEqual(stats["max_abs_error"], 0)
        self.assertEqual(stats["min_cosine"], 1)

    def test_reordered_ids_with_corresponding_matrix_pass(self):
        for name in VECTOR_FILES:
            write_json(self.candidate/name, vector_storage(reverse=True))
        self.mutate("kv_store_text_chunks.json", lambda value: None)
        report = self.compare()
        self.assertTrue(report["passed"])
        self.assertLess(report["strict_file_bytes_identical_rate"], 1)
        for name in VECTOR_FILES:
            self.assertEqual(report["files"][name]["matrix_float32"]["strict_byte_identical_rate"], 1)

    def test_matrix_wrong_row_alignment_fails(self):
        def swap(value):
            matrix = np.frombuffer(base64.b64decode(value["matrix"]), dtype=np.float32).reshape(2, 3)
            value["matrix"] = base64.b64encode(matrix[::-1].tobytes()).decode()
        self.mutate("vdb_chunks.json", swap)
        report = self.compare()
        self.assertFalse(report["passed"])
        self.assertEqual(report["files"]["vdb_chunks.json"]["matrix_float32"]["different_vector_ids"], ["chunk-a", "chunk-b"])

    def test_row_vector_wrong_alignment_fails(self):
        def swap(value):
            a, b = value["data"]
            a["vector"], b["vector"] = b["vector"], a["vector"]
        self.mutate("vdb_entities.json", swap)
        self.assertFalse(self.compare()["passed"])

    def test_metadata_reordered_without_matrix_fails(self):
        self.mutate("vdb_relationships.json", lambda value: value["data"].reverse())
        self.assertFalse(self.compare()["passed"])

    def test_content_change_fails(self):
        self.mutate("kv_store_text_chunks.json", lambda v: v["chunk-a"].update(content="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_missing_chunk_fails(self):
        self.mutate("kv_store_text_chunks.json", lambda v: v.pop("chunk-a"))
        report = self.compare()
        self.assertFalse(report["passed"])
        self.assertEqual(report["files"]["kv_store_text_chunks.json"]["missing_ids"], ["chunk-a"])

    def test_source_id_change_fails(self):
        self.mutate("vdb_chunks.json", lambda v: v["data"][0].update(source_id="wrong-source"))
        self.assertFalse(self.compare()["passed"])

    def test_schema_timestamps_pass(self):
        for name in VECTOR_FILES:
            self.mutate(name, lambda v: [row.update(__created_at__=900) for row in v["data"]])
        self.mutate("kv_store_text_chunks.json", lambda v: [row.update(create_time=900, update_time=901) for row in v.values()])
        self.mutate("kv_store_doc_status.json", lambda v: v["doc-a"].update(
            created_at="900", updated_at="901", metadata={
                **v["doc-a"]["metadata"], "processing_start_time": 900, "processing_end_time": 910}))
        self.mutate("structured_evidence_index_v1.json.gz", lambda v: v["storage_signature"].update(mtime_ns=999))
        graph = self.candidate/"graph_chunk_entity_relation.graphml"
        graph.write_text(graph.read_text().replace(">100<", ">999<"))
        self.assertTrue(self.compare()["passed"])

    def test_raw_item_timestamp_is_not_ignored(self):
        self.mutate("kv_store_text_chunks.json", lambda v: v["chunk-a"]["raw_item"].update(created_at="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_source_items_timestamp_is_not_ignored(self):
        self.mutate("structural_source_inventory/doc-a.json", lambda v: v["source_items"][0].update(created_at="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_doc_status_nested_source_timestamp_is_not_ignored(self):
        self.mutate("kv_store_doc_status.json", lambda v: v["doc-a"]["metadata"]["raw_item"].update(created_at="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_vector_nested_original_timestamp_is_not_ignored(self):
        self.mutate("vdb_chunks.json", lambda v: v["data"][0]["raw_item"].update(created_at="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_graph_attribute_change_fails(self):
        graph = self.candidate/"graph_chunk_entity_relation.graphml"
        graph.write_text(graph.read_text().replace("source-a", "wrong-source"))
        self.assertFalse(self.compare()["passed"])

    def test_evidence_content_change_fails(self):
        self.mutate("structured_evidence_index_v1.json.gz", lambda v: v["index"]["candidates"][0].update(content="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_evidence_raw_timestamp_and_signature_size_are_strict(self):
        self.mutate("structured_evidence_index_v1.json.gz", lambda v: v["storage_signature"].update(size=124))
        self.assertFalse(self.compare()["passed"])
        shutil.copy2(self.reference/"structured_evidence_index_v1.json.gz", self.candidate/"structured_evidence_index_v1.json.gz")
        self.mutate("structured_evidence_index_v1.json.gz", lambda v: v["index"]["candidates"][0]["raw_item"].update(created_at="altered"))
        self.assertFalse(self.compare()["passed"])

    def test_gzip_container_mtime_does_not_matter(self):
        path = self.candidate/"structured_evidence_index_v1.json.gz"
        path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()), mtime=999))
        self.assertTrue(self.compare()["passed"])

    def test_compression_difference_preserves_decoded_row_bytes(self):
        def recompress(value):
            for row in value["data"]:
                decoded = zlib.decompress(base64.b64decode(row["vector"]))
                row["vector"] = base64.b64encode(zlib.compress(decoded, level=0)).decode()
        self.mutate("vdb_chunks.json", recompress)
        report = self.compare()
        self.assertTrue(report["passed"])
        self.assertEqual(report["files"]["vdb_chunks.json"]["row_vector_float16"]["strict_byte_identical_rate"], 1)
        self.assertLess(report["files"]["vdb_chunks.json"]["row_encoded_byte_identical_rate"], 1)

    def test_duplicate_vector_id_fails(self):
        self.mutate("vdb_chunks.json", lambda v: v["data"][1].update(__id__="chunk-a"))
        self.assertFalse(self.compare()["passed"])

    def test_missing_vector_store_fails(self):
        (self.candidate/"vdb_entities.json").unlink()
        self.assertFalse(self.compare()["passed"])

    def test_cli_writes_report_and_nonzero_on_change(self):
        output = self.root/"report.json"
        args = [sys.executable, str(Path(__file__).with_name("compare_execution_indexes.py")),
                "--reference", str(self.reference), "--candidate", str(self.candidate), "--output", str(output)]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(load_json(output)["passed"])
        self.mutate("kv_store_text_chunks.json", lambda v: v.pop("chunk-a"))
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(load_json(output)["passed"])


    def test_graph_node_order_and_undirected_edge_orientation_pass(self):
        graph = self.candidate/"graph_chunk_entity_relation.graphml"
        text = graph.read_text()
        text = text.replace('<edge source="a" target="b">', '<edge source="b" target="a">')
        graph.write_text(text)
        self.assertTrue(self.compare()["passed"])

    def test_graph_edge_content_difference_has_stable_identity(self):
        graph = self.candidate/"graph_chunk_entity_relation.graphml"
        text = graph.read_text().replace(
            '<edge source="a" target="b"><data key="created">100</data><data key="source">source-a</data></edge>',
            '<edge source="a" target="b"><data key="created">100</data><data key="source">wrong-source</data></edge>')
        graph.write_text(text)
        result = self.compare()["files"]["graph_chunk_entity_relation.graphml"]["edges"]
        self.assertFalse(result["passed"])
        self.assertEqual(result["missing_ids"], [])
        self.assertEqual(result["extra_ids"], [])
        self.assertEqual(result["changed_count"], 1)

    def test_tiny_float32_difference_passes_but_reports_bytes_and_error(self):
        def perturb(value):
            matrix = np.frombuffer(base64.b64decode(value["matrix"]), dtype=np.float32).copy().reshape(2, 3)
            matrix[0, 1] = 5e-7
            value["matrix"] = base64.b64encode(matrix.tobytes()).decode()
        self.mutate("vdb_chunks.json", perturb)
        result = self.compare()["files"]["vdb_chunks.json"]["matrix_float32"]
        self.assertTrue(result["passed"])
        self.assertEqual(result["strict_byte_identical_rate"], 0.5)
        self.assertGreater(result["max_abs_error"], 0)

    def test_cli_output_cannot_mutate_either_storage(self):
        for storage in (self.reference, self.candidate):
            output = storage/"report.json"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("compare_execution_indexes.py")),
                 "--reference", str(self.reference), "--candidate", str(self.candidate), "--output", str(output)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)


