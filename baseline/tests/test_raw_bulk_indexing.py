"""Compare serial and bulk raw construction with real storage and fake embeddings."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


class RawBulkIndexingTests(unittest.TestCase):
    def test_identical_chunks_vectors_sources_and_failed_retry(self):
        with tempfile.TemporaryDirectory(prefix="raw-bulk-equivalence-") as temporary:
            work = Path(temporary)
            image = work / "source.png"
            Image.new("RGB", (8, 8), "navy").save(image)
            sources = []
            for name in ("alpha", "beta"):
                sources.append({"file_path": name + ".pdf", "content": [
                    {"type": "text", "text": name + " source labels.\n\nShared actual paragraph.\n\nLast source paragraph.", "page_idx": 0},
                    {"type": "image", "img_path": str(image), "page_idx": 0, "image_caption": "Figure 1: Pressure", "image_footnote": None},
                    {"type": "image", "img_path": str(image), "page_idx": 1},
                    {"type": "image", "img_path": str(image), "page_idx": 1},
                    {"type": "table", "table_body": "<table><tr><td>Flow</td><td>3 m³/s</td></tr></table>", "table_caption": "Actual flow values", "page_idx": 0},
                    {"type": "equation", "latex": "P=F/A", "page_idx": 1},
                    {"type": "diagram", "content": "Original custom source structure.", "page_idx": 1},
                ]})
            sources.extend([
                {"file_path": "image-only.pdf", "content": [{"type": "image", "img_path": str(image), "page_idx": 3}]},
                {"file_path": "table-only.pdf", "content": [{"type": "table", "table_body": "Actual raw rows: 1,2,3", "page_idx": 0}]},
                {"file_path": "equation-only.pdf", "content": [{"type": "equation", "text": "E=mc²", "page_idx": 0}]},
                {"file_path": "copy-a.pdf", "content": [{"type": "text", "text": "Identical exact source text.", "page_idx": 0}]},
                {"file_path": "copy-b.pdf", "content": [{"type": "text", "text": "Identical exact source text.", "page_idx": 0}]},
            ])
            (work / "sources.json").write_text(json.dumps(sources, ensure_ascii=False), encoding="utf-8")
            code = textwrap.dedent(r'''
                import asyncio
                import hashlib
                import importlib.util
                import json
                import math
                import os
                from pathlib import Path
                import sys
                import numpy as np

                root = Path.cwd()
                work, mode = Path(sys.argv[1]), sys.argv[2]
                storage = work / mode
                sources = json.loads((work / "sources.json").read_text())
                config = work / (mode + ".env")
                config.write_text(
                    "BUILD_RAW_EVIDENCE_ONLY=1\nLIGHT_BUILD_CHUNKS_ONLY=0\n"
                    "BUILD_COMPACT_GRAPH_DESCRIPTIONS=0\nQUERY_MODE=naive\n"
                    f"RAG_STORAGE={storage}\nDOC_FILE_PATH={work}\nLOG_DIR={work / 'logs'}\n"
                    "EMBEDDING_DIM=32\nCHUNK_SIZE=300\nCHUNK_OVERLAP_SIZE=15\n"
                    "MAX_ASYNC=1\nBUILD_LLM_MAX_ASYNC=1\nMAX_GLEANING=0\n"
                    "BUILD_EMBEDDING_BATCH_NUM=4\nEMBEDDING_FUNC_MAX_ASYNC=2\n"
                    "LLM_BINDING_HOST=http://127.0.0.1:9/v1\n"
                    "VLLM_BINDING_HOST=http://127.0.0.1:9/v1\nQUERY_CLOUD_GENERATION=false\n"
                )
                os.environ["DOTENV_FILE"] = str(config)
                scripts = root / "rag-anything-experiments" / "rag_scripts"
                sys.path.insert(0, str(scripts))
                spec = importlib.util.spec_from_file_location("raw_bulk_test_builder", scripts / "rag_build_index_vllm.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                calls = {"generation": 0, "embedding": 0, "texts": 0}
                async def forbidden(*args, **kwargs):
                    calls["generation"] += 1
                    raise AssertionError("Raw bulk construction attempted generation")
                async def embeddings(texts):
                    calls["embedding"] += 1
                    calls["texts"] += len(texts)
                    await asyncio.sleep(0)
                    vectors = np.asarray([
                        [(byte - 127.5) / 127.5 for byte in hashlib.sha256(text.encode()).digest()]
                        for text in texts
                    ], dtype=np.float32)
                    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
                module.llm_model_func = forbidden
                module.vision_model_func = forbidden
                module.openai_complete_if_cache = forbidden
                module.vllm_embedding_async = embeddings

                async def check():
                    builder = module.VLLMRAGIntegration()
                    assert await builder.initialize_rag()
                    rag = builder.rag
                    original_chunker = rag.lightrag.chunking_func
                    async def async_chunker(*args):
                        return original_chunker(*args)
                    rag.lightrag.chunking_func = async_chunker
                    options = {"split_by_character": "\n\n", "split_by_character_only": True}
                    if mode == "serial":
                        for source in sources:
                            await rag.insert_content_list(source["content"], file_path=source["file_path"],
                                                          display_stats=False, **options)
                    else:
                        prepared = [await rag._prepare_raw_bulk_document(
                            source["content"], source["file_path"], **options,
                        ) for source in sources]
                        assert calls["embedding"] == calls["generation"] == 0
                        if mode == "retry":
                            original_upsert = rag.lightrag.chunks_vdb.upsert
                            async def failing_upsert(_data):
                                raise OSError("injected bulk vector failure")
                            rag.lightrag.chunks_vdb.upsert = failing_upsert
                            try:
                                await rag._commit_raw_bulk_documents(prepared)
                            except OSError:
                                pass
                            else:
                                raise AssertionError("Bulk vector failure was swallowed")
                            for document in prepared:
                                status = await rag.lightrag.doc_status.get_by_id(document["doc_id"])
                                assert status["status"] == "failed" and status["chunks_list"] == [] and status["chunks_count"] == 0, status
                            rag.lightrag.chunks_vdb.upsert = original_upsert
                        result = await rag._commit_raw_bulk_documents(prepared)
                        assert result == {"total": len(sources), "success": len(sources), "skipped": 0, "failed": 0}, result
                        before = calls["embedding"]
                        repeat = await rag._commit_raw_bulk_documents(prepared)
                        assert repeat == {"total": len(sources), "success": 0, "skipped": len(sources), "failed": 0}, repeat
                        assert calls["embedding"] == before
                    assert calls["generation"] == builder.generation_calls == 0
                    await rag.finalize_storages()
                    chunks = json.loads((storage / "kv_store_text_chunks.json").read_text())
                    full_docs = json.loads((storage / "kv_store_full_docs.json").read_text())
                    statuses = json.loads((storage / "kv_store_doc_status.json").read_text())
                    vectors = json.loads((storage / "vdb_chunks.json").read_text())
                    assert len(statuses) == len(sources) == 7 and len(chunks) == len(vectors["data"]) == 23
                    assert all(status["status"] == "processed" for status in statuses.values())
                    assert calls["texts"] == len(chunks)
                    assert json.loads((storage / "vdb_entities.json").read_text())["data"] == []
                    assert json.loads((storage / "vdb_relationships.json").read_text())["data"] == []
                    if mode != "serial":
                        assert calls["embedding"] == math.ceil(len(chunks) / 4), calls
                    (work / (mode + "-result.json")).write_text(json.dumps({"calls": calls}))
                asyncio.run(check())
            ''')
            for mode in ("serial", "bulk", "retry"):
                result = subprocess.run([sys.executable, "-c", code, str(work), mode], cwd=ROOT,
                                        text=True, capture_output=True, timeout=90)
                self.assertEqual(result.returncode, 0, mode + "\n" + result.stdout[-7000:] + result.stderr[-7000:])
            snapshots = {}
            for mode in ("serial", "bulk", "retry"):
                storage = work / mode
                chunks = json.loads((storage / "kv_store_text_chunks.json").read_text())
                chunks = {key: {field: value for field, value in row.items()
                                if field not in ("create_time", "update_time")}
                          for key, row in chunks.items()}
                full_docs = json.loads((storage / "kv_store_full_docs.json").read_text())
                full_docs = {key: {field: value for field, value in row.items()
                                   if field not in ("create_time", "update_time")}
                             for key, row in full_docs.items()}
                vectors = json.loads((storage / "vdb_chunks.json").read_text())
                vectors["data"] = [{key: value for key, value in row.items() if key != "__created_at__"}
                                   for row in vectors["data"]]
                snapshots[mode] = {"chunks": chunks, "full_docs": full_docs, "vectors": vectors}
            self.assertEqual(snapshots["serial"], snapshots["bulk"])
            self.assertEqual(snapshots["serial"], snapshots["retry"])
            serial = json.loads((work / "serial-result.json").read_text())["calls"]
            bulk = json.loads((work / "bulk-result.json").read_text())["calls"]
            self.assertEqual((serial["texts"], bulk["texts"]), (23, 23))
            self.assertGreater(serial["embedding"], bulk["embedding"])


if __name__ == "__main__":
    unittest.main()
