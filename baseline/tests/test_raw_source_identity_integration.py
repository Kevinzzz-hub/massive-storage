"""Check raw source identity and complete document status using real LightRAG storage."""

from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RawSourceIdentityIntegrationTests(unittest.TestCase):
    def test_modal_only_identical_text_async_chunking_failure_retry_and_skip(self):
        code = textwrap.dedent(r'''
            import asyncio
            import hashlib
            import importlib.util
            import json
            import os
            from pathlib import Path
            import sys
            import tempfile
            import numpy as np
            from PIL import Image

            root = Path.cwd()
            with tempfile.TemporaryDirectory(prefix="raw-source-identity-") as temporary:
                work = Path(temporary)
                inputs = work / "parsed"
                inputs.mkdir()
                image = inputs / "original.png"
                Image.new("RGB", (8, 8), "navy").save(image)
                config = work / "selected.env"
                config.write_text(
                    "BUILD_RAW_EVIDENCE_ONLY=1\nLIGHT_BUILD_CHUNKS_ONLY=0\n"
                    "BUILD_COMPACT_GRAPH_DESCRIPTIONS=0\nQUERY_MODE=naive\n"
                    f"RAG_STORAGE={work / 'storage'}\nDOC_FILE_PATH={inputs}\n"
                    f"PARSER_OUTPUT_DIR={inputs}\nLOG_DIR={work / 'logs'}\n"
                    "EMBEDDING_DIM=32\nCHUNK_SIZE=300\nCHUNK_OVERLAP_SIZE=15\n"
                    "MAX_ASYNC=1\nBUILD_LLM_MAX_ASYNC=1\nMAX_GLEANING=0\n"
                    "BUILD_EMBEDDING_BATCH_NUM=10\nEMBEDDING_FUNC_MAX_ASYNC=2\n"
                    "LLM_BINDING_HOST=http://127.0.0.1:9/v1\n"
                    "VLLM_BINDING_HOST=http://127.0.0.1:9/v1\nQUERY_CLOUD_GENERATION=false\n"
                )
                os.environ["DOTENV_FILE"] = str(config)
                scripts = root / "rag-anything-experiments" / "rag_scripts"
                sys.path.insert(0, str(scripts))
                spec = importlib.util.spec_from_file_location("source_identity_builder", scripts / "rag_build_index_vllm.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                calls = {"embedding": 0, "generation": 0}

                async def forbidden(*args, **kwargs):
                    calls["generation"] += 1
                    raise AssertionError("Raw source insertion attempted generation")

                async def embeddings(texts):
                    calls["embedding"] += 1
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
                    lightrag = rag.lightrag
                    documents = {
                        "image.pdf": [{"type": "image", "img_path": str(image), "page_idx": 0}],
                        "table.pdf": [{"type": "table", "table_body": "<table><tr><td>Flow</td><td>3 m³/s</td></tr></table>", "page_idx": 0}],
                        "equation.pdf": [{"type": "equation", "latex": "P=F/A", "page_idx": 0}],
                    }
                    for source, content in documents.items():
                        await rag.insert_content_list(content, file_path=source, display_stats=False)
                        doc_id = rag._generate_raw_source_doc_id(content, source)
                        status = await lightrag.doc_status.get_by_id(doc_id)
                        assert status["status"] == "processed" and status["chunks_count"] == 1, status
                        full_doc = await lightrag.full_docs.get_by_id(doc_id)
                        assert json.loads(full_doc["content"]) == content and full_doc["file_path"] == source
                        chunk = await lightrag.text_chunks.get_by_id(status["chunks_list"][0])
                        assert chunk["is_multimodal"] and chunk["full_doc_id"] == doc_id and chunk["file_path"] == source

                    identical = [{"type": "text", "text": "Identical actual source words.", "page_idx": 0}]
                    documents.update({"copy-a.pdf": identical, "copy-b.pdf": identical})
                    identical_ids = []
                    for source in ("copy-a.pdf", "copy-b.pdf"):
                        await rag.insert_content_list(identical, file_path=source, display_stats=False)
                        doc_id = rag._generate_raw_source_doc_id(identical, source)
                        status = await lightrag.doc_status.get_by_id(doc_id)
                        assert status["status"] == "processed" and status["file_path"] == source, status
                        identical_ids.extend(status["chunks_list"])
                    assert len(set(identical_ids)) == 2, identical_ids
                    assert len({rag._generate_raw_source_doc_id(identical, source) for source in ("copy-a.pdf", "copy-b.pdf")}) == 2

                    original_chunker = lightrag.chunking_func
                    async def async_chunker(*args):
                        return original_chunker(*args)
                    lightrag.chunking_func = async_chunker
                    shared = "Shared paragraph: the pump carries water at 3 m³/s."
                    common_ids = []
                    for source, specific in (("shared-a.pdf", "Alpha observations."), ("shared-b.pdf", "Beta observations.")):
                        content = [{"type": "text", "text": specific + "\n\n" + shared, "page_idx": 0}]
                        documents[source] = content
                        await rag.insert_content_list(content, file_path=source, display_stats=False,
                            split_by_character="\n\n", split_by_character_only=True)
                        status = await lightrag.doc_status.get_by_id(rag._generate_raw_source_doc_id(content, source))
                        assert status["status"] == "processed" and status["chunks_count"] == 2, status
                        for chunk_id in status["chunks_list"]:
                            chunk = await lightrag.text_chunks.get_by_id(chunk_id)
                            assert chunk["file_path"] == source
                            if chunk["content"] == shared:
                                common_ids.append(chunk_id)
                    assert len(common_ids) == len(set(common_ids)) == 2, common_ids

                    retry_content = [{"type": "text", "text": "Failed then retried source.", "page_idx": 0}]
                    retry_id = rag._generate_raw_source_doc_id(retry_content, "retry.pdf")
                    real_upsert = lightrag.chunks_vdb.upsert
                    failed_chunk_ids = []
                    async def fail_vectors(data):
                        failed_chunk_ids.extend(data)
                        raise OSError("injected vector failure")
                    lightrag.chunks_vdb.upsert = fail_vectors
                    try:
                        await rag.insert_content_list(retry_content, file_path="retry.pdf", display_stats=False)
                    except OSError:
                        pass
                    else:
                        raise AssertionError("Injected vector failure was swallowed")
                    failed = await lightrag.doc_status.get_by_id(retry_id)
                    assert failed["status"] == "failed" and failed["chunks_list"] == [] and failed["chunks_count"] == 0, failed
                    lightrag.chunks_vdb.upsert = real_upsert
                    await rag.insert_content_list(retry_content, file_path="retry.pdf", display_stats=False)
                    retry_status = await lightrag.doc_status.get_by_id(retry_id)
                    assert retry_status["status"] == "processed" and retry_status["chunks_count"] == 1, retry_status
                    assert retry_status["chunks_list"] == failed_chunk_ids, (retry_status, failed_chunk_ids)
                    before = calls["embedding"]
                    stable_ids = list(retry_status["chunks_list"])
                    await rag.insert_content_list(retry_content, file_path="retry.pdf", display_stats=False)
                    assert calls["embedding"] == before
                    assert (await lightrag.doc_status.get_by_id(retry_id))["chunks_list"] == stable_ids

                    try:
                        await rag.insert_content_list([], file_path="empty.pdf", display_stats=False)
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("Empty source incorrectly marked processed")
                    empty = await lightrag.doc_status.get_by_id(rag._generate_raw_source_doc_id([], "empty.pdf"))
                    assert empty["status"] == "failed" and not empty["chunks_list"], empty
                    assert calls["generation"] == builder.generation_calls == 0, calls
                    await rag.finalize_storages()
                    storage = work / "storage"
                    statuses = json.loads((storage / "kv_store_doc_status.json").read_text())
                    chunks = json.loads((storage / "kv_store_text_chunks.json").read_text())
                    vectors = json.loads((storage / "vdb_chunks.json").read_text())["data"]
                    assert len(statuses) == 9 and len(chunks) == len(vectors) == 10, (len(statuses), len(chunks), len(vectors))
                    assert {chunk["file_path"] for chunk in chunks.values()} == set(documents) | {"retry.pdf"}
                    assert json.loads((storage / "vdb_entities.json").read_text())["data"] == []
                    assert json.loads((storage / "vdb_relationships.json").read_text())["data"] == []
                    assert json.loads((storage / "chunks_only_index.json").read_text())["modal_description_mode"] == "raw"
                asyncio.run(check())
        ''')
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout[-7000:] + result.stderr[-7000:])


if __name__ == "__main__":
    unittest.main()
