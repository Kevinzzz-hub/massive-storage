import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from lightrag.constants import GRAPH_FIELD_SEP

PATH = Path(__file__).resolve().parents[1] / "rag-anything-experiments/rag_scripts/structural_graph.py"
spec = importlib.util.spec_from_file_location("structural_test", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Tokenizer:
    def encode(self, value):
        return list(value)
    def decode(self, tokens):
        return "".join(tokens)


class Store:
    def __init__(self):
        self.data = {}
    async def upsert(self, value):
        self.data.update(value)
    async def index_done_callback(self):
        pass


class Graph:
    def __init__(self, fail=False):
        self.nodes, self.edges = {}, {}
        self.fail = fail
    async def upsert_node(self, name, node_data):
        if self.fail:
            raise RuntimeError("synthetic graph failure")
        self.nodes[name] = node_data
    async def upsert_edge(self, left, right, edge_data):
        self.edges[left, right] = edge_data


def fake_rag(path, fail=False):
    import logging
    lr = SimpleNamespace(tokenizer=Tokenizer(), chunk_entity_relation_graph=Graph(fail))
    for key in ("text_chunks", "chunks_vdb", "entities_vdb", "relationships_vdb",
                "entity_chunks", "relation_chunks", "full_docs", "full_entities",
                "full_relations", "doc_status"):
        setattr(lr, key, Store())
    async def done():
        pass
    lr._insert_done = done
    return SimpleNamespace(lightrag=lr, logger=logging.getLogger("structural_test"),
                           config=SimpleNamespace(working_dir=str(path)))


class StructuralTests(unittest.IsolatedAsyncioTestCase):
    async def test_captionless_images_pages_and_original_fields_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.jpg"
            image.write_bytes(b"source image sentinel")
            items = [dict(type="text", text="Original qualifier: only a few.", page_idx=0),
                     dict(type="image", img_path=str(image), image_caption=[], page_idx=0)]
            plan = module.plan_document(items, "a.pdf", Tokenizer())
            self.assertEqual(plan["source_items"], items)
            self.assertEqual(len(plan["modal_items"]), 1)
            self.assertTrue(any(r["entity_type"] == "image" for r in plan["nodes"].values()))
            for row in list(plan["nodes"].values()) + plan["edges"]:
                self.assertTrue(set(row["source_id"].split(GRAPH_FIELD_SEP)) <= set(plan["chunks"]))
            profile = module.enable_structural_build(fake_rag(tmp))
            self.assertFalse(profile["semantic_graph_equivalence"])

    async def test_same_content_in_two_documents_has_distinct_source_identity(self):
        items = [dict(type="text", text="Same text in separate source documents.", page_idx=0)]
        a = module.plan_document(items, "a.pdf", Tokenizer())
        b = module.plan_document(items, "b.pdf", Tokenizer())
        self.assertNotEqual(a["doc_id"], b["doc_id"])
        self.assertFalse(set(a["chunks"]) & set(b["chunks"]))

    async def test_long_table_is_split_and_full_raw_table_retained(self):
        body = "<table>" + "numeric row 123 456; " * 130 + "</table>"
        item = dict(type="table", table_body=body, table_footnote=["scope condition"], page_idx=1)
        plan = module.plan_document([item], "table.pdf", Tokenizer())
        self.assertGreater(len(plan["chunks"]), 1)
        for row in plan["chunks"].values():
            self.assertEqual(row["raw_item"], item)
            self.assertLess(len(row["content"]), 1200)
        self.assertEqual(plan["source_items"][0]["table_body"], body)

    async def test_processed_status_only_after_complete_storage_and_source_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            rag = fake_rag(tmp)
            items = [dict(type="text", text="Alpha source paragraph.", page_idx=0),
                     dict(type="equation", text="E=mc^2", latex="E=mc^2", page_idx=1)]
            await module.insert_structural(rag, items, "physics.pdf")
            self.assertEqual(len(rag.lightrag.doc_status.data), 1)
            status = next(iter(rag.lightrag.doc_status.data.values()))
            self.assertEqual(status["status"], "processed")
            self.assertEqual(status["chunks_count"], len(rag.lightrag.text_chunks.data))
            self.assertTrue(list((Path(tmp) / "structural_source_inventory").glob("*.json")))
            self.assertEqual(set(rag.lightrag.chunks_vdb.data), set(rag.lightrag.text_chunks.data))

    async def test_failure_is_not_reported_as_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            rag = fake_rag(tmp, fail=True)
            with self.assertRaises(RuntimeError):
                await module.insert_structural(rag, [dict(type="text", text="source", page_idx=0)], "a.pdf")
            self.assertEqual(next(iter(rag.lightrag.doc_status.data.values()))["status"], "failed")

    async def test_missing_image_and_invalid_page_fail_closed(self):
        with self.assertRaises(FileNotFoundError):
            module.plan_document([dict(type="image", img_path="/not/a/source/image.jpg", page_idx=0)],
                                 "a.pdf", Tokenizer())
        with self.assertRaises(ValueError):
            module.plan_document([dict(type="text", text="source", page_idx=-1)], "a.pdf", Tokenizer())

    async def test_structural_image_chunks_reach_frozen_query_image_messages(self):
        """Exercise the unchanged query path with real image bytes, no model."""
        import base64
        import logging
        from io import BytesIO
        from PIL import Image
        from raganything.query import QueryMixin

        with tempfile.TemporaryDirectory() as tmp:
            figure = Path(tmp) / "captionless.png"
            table_image = Path(tmp) / "table.png"
            Image.new("RGB", (8, 8), "navy").save(figure)
            Image.new("RGB", (8, 8), "orange").save(table_image)
            items = [
                dict(type="image", img_path=str(figure), image_caption=[], page_idx=0),
                dict(type="table", img_path=str(table_image), table_caption=["Values"],
                     table_body="<table>" + "<tr><td>123</td></tr>" * 120 + "</table>",
                     page_idx=1),
            ]
            plan = module.plan_document(items, "visual.pdf", Tokenizer())
            # A long table repeats its original image path across multiple chunks.
            self.assertGreater(len(plan["modal_items"][1]["chunk_ids"]), 1)
            prompt = "\n\n".join(row["content"] for row in plan["chunks"].values())
            query = QueryMixin()
            query.logger = logging.getLogger(__name__)
            query.config = SimpleNamespace(parser_output_dir=str(Path(tmp) / "parsed"))
            enhanced, count = await query._process_image_paths_for_vlm(
                prompt, max_images=2)
            self.assertEqual(count, 2)
            self.assertEqual(enhanced.count("[VLM_IMAGE_1]"), 1)
            self.assertEqual(enhanced.count("[VLM_IMAGE_2]"), 1)
            messages = query._build_vlm_messages_with_images(
                enhanced, "What are the values?", "")
            payloads = [
                part["image_url"]["url"]
                for message in messages if isinstance(message.get("content"), list)
                for part in message["content"] if part.get("type") == "image_url"
            ]
            self.assertEqual(len(payloads), 2)
            # Verify the payloads contain original image bytes, not just paths.
            expected = {figure.read_bytes(), table_image.read_bytes()}
            actual = {base64.b64decode(value.split(",", 1)[1]) for value in payloads}
            self.assertEqual(actual, expected)
            for value in actual:
                with Image.open(BytesIO(value)) as image:
                    self.assertEqual(image.size, (8, 8))

    async def test_image_without_original_asset_path_fails_closed(self):
        with self.assertRaises(ValueError):
            module.plan_document(
                [dict(type="image", image_caption=["A figure"], page_idx=0)],
                "missing-asset.pdf", Tokenizer())

    async def test_graphml_roundtrip_escapes_controls_without_changing_source(self):
        import networkx as nx
        controls = "".join(chr(i) for i in range(32) if i not in (9, 10, 13))
        literal = r"literal \u000b and \LaTeX"
        raw_text = "Original source: 中文 and unicode 😀\t\n" + controls + literal
        raw_table = "<table><tr><td>123\x0b456</td></tr></table>"
        items = [
            dict(type="text", text=raw_text, text_level=1, page_idx=0),
            dict(type="table", table_caption=["Original\x0btable"],
                 table_body=raw_table, page_idx=0),
        ]
        original = [dict(i) for i in items]
        plan = module.plan_document(items, "source\x0bname.pdf", Tokenizer())
        self.assertEqual(plan["source_items"], original)
        self.assertEqual(items, original)
        self.assertIn(raw_text, "\n".join(
            row["content"] for row in plan["chunks"].values()
            if not row.get("is_multimodal")))
        modal = [row for row in plan["chunks"].values() if row.get("is_multimodal")]
        self.assertEqual(modal[0]["raw_item"]["table_body"], raw_table)
        self.assertTrue(all(row["file_path"] == "source\x0bname.pdf"
                            for row in plan["chunks"].values()))
        for value in (raw_text, literal, controls, "\uFFFE\uFFFF", "\ud800"):
            self.assertEqual(module.restore_graph_string(module.graph_string(value)), value)
        self.assertNotEqual(module.graph_string("\x0b"), module.graph_string(r"\u000b"))
        graph = nx.Graph()
        for name, row in plan["nodes"].items():
            graph.add_node(name, **row)
        for row in plan["edges"]:
            graph.add_edge(row["src_id"], row["tgt_id"],
                           **{k: v for k, v in row.items()
                              if k not in ("src_id", "tgt_id")})
        self.assertEqual(set(graph.nodes), set(plan["nodes"]))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "structural.graphml"
            nx.write_graphml(graph, target)
            restored = nx.read_graphml(target)
        self.assertEqual(set(restored.nodes), set(graph.nodes))
        for name, row in graph.nodes(data=True):
            self.assertEqual(restored.nodes[name], row)
        for left, right, row in graph.edges(data=True):
            self.assertEqual(restored.edges[left, right], row)
