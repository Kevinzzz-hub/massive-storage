"""Real LightRAG storage checks for generation-free raw construction.

The subprocess uses deterministic vectors and raises on every LLM/VLM attempt.
No model service, cloud API, or source dataset is needed.
"""

from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RawBuildIntegrationTests(unittest.TestCase):
    def test_real_storage_modal_completeness_and_repeat_profile(self):
        code = textwrap.dedent(r'''
            import asyncio
            import gzip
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
            with tempfile.TemporaryDirectory(prefix="raw-build-integration-") as temporary:
                work = Path(temporary)
                inputs = work / "input"
                inputs.mkdir()
                for name in ("alpha", "beta"):
                    document = inputs / name
                    document.mkdir()
                    Image.new("RGB", (8, 8), (120, 30, 40)).save(document / "captioned.png")
                    Image.new("RGB", (8, 8), (40, 30, 120)).save(document / "captionless.png")
                    items = [
                        {"type": "text", "text": f"{name} source heading and pump operating facts.",
                         "text_level": 1, "page_idx": 0, "bbox": [0,0,100,20]},
                        {"type": "table", "table_body": "<table><tr><td>Pump A</td><td>17</td></tr></table>",
                         "table_caption": [f"{name} measured readings"], "page_idx": 0,
                         "bbox": [0,20,100,50]},
                        {"type": "image", "img_path": str(document / "captioned.png"),
                         "image_caption": [f"Figure 1: {name} pump connections"],
                         "image_footnote": [], "page_idx": 0, "bbox": [0,50,100,100]},
                        {"type": "image", "img_path": str(document / "captionless.png"),
                         "image_caption": [], "image_footnote": [], "page_idx": 1,
                         "bbox": [0,0,100,100]},
                        {"type": "equation", "text": "E = mc^2", "page_idx": 1,
                         "bbox": [0,100,100,120]},
                    ]
                    (document / f"{name}_content_list.json").write_text(json.dumps(items))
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
                spec = importlib.util.spec_from_file_location("offline_raw_builder", scripts / "rag_build_index_vllm.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                calls = {"generation": 0, "embedding": 0}

                async def forbidden(*args, **kwargs):
                    calls["generation"] += 1
                    raise AssertionError("Raw integration attempted LLM/VLM generation")

                async def deterministic_embeddings(texts):
                    calls["embedding"] += 1
                    vectors = np.asarray([
                        [(byte - 127.5) / 127.5 for byte in hashlib.sha256(text.encode()).digest()]
                        for text in texts
                    ], dtype=np.float32)
                    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

                module.llm_model_func = forbidden
                module.vision_model_func = forbidden
                module.openai_complete_if_cache = forbidden
                module.vllm_embedding_async = deterministic_embeddings

                async def check():
                    builder = module.VLLMRAGIntegration()
                    assert await builder.initialize_rag()
                    summary = await builder.insert_content_list_debug_v1(inputs)
                    assert summary == {"total": 2, "success": 2, "skipped": 0, "failed": 0}, summary
                    builder.rag._structured_evidence_index = None
                    cache = await asyncio.to_thread(builder.rag._load_structured_evidence_index)
                    assert len(cache["image_gallery"]) == 4, cache
                    assert len(cache["source_pages"]) == 4, cache
                    assert calls["generation"] == 0, calls
                    assert builder.generation_calls == 0
                    assert calls["embedding"] > 0, calls
                    await builder.rag.finalize_storages()
                    storage = work / "storage"
                    statuses = json.loads((storage / "kv_store_doc_status.json").read_text())
                    chunks = json.loads((storage / "kv_store_text_chunks.json").read_text())
                    vectors = json.loads((storage / "vdb_chunks.json").read_text())["data"]
                    assert len(statuses) == 2, statuses
                    assert len(chunks) == len(vectors) == 10, (len(chunks), len(vectors))
                    assert sum(bool(value.get("is_multimodal")) for value in chunks.values()) == 8
                    assert any("E = mc^2" in value["content"] for value in chunks.values())
                    assert any("Pump A" in value["content"] and "17" in value["content"] for value in chunks.values())
                    assert all(value["status"] == "processed" and value["chunks_count"] == 5
                               for value in statuses.values()), statuses
                    for filename in ("vdb_entities.json", "vdb_relationships.json"):
                        assert json.loads((storage / filename).read_text())["data"] == []
                    marker = json.loads((storage / "chunks_only_index.json").read_text())
                    assert marker["modal_description_mode"] == "raw", marker
                    with gzip.open(storage / "structured_evidence_index_v1.json.gz", "rt") as stream:
                        persisted = json.load(stream)
                    assert persisted["version"] == 2, persisted.keys()
                    before = calls["embedding"]
                    repeat = module.VLLMRAGIntegration()
                    assert await repeat.initialize_rag()
                    second = await repeat.insert_content_list_debug_v1(inputs)
                    assert second == {"total": 2, "success": 0, "skipped": 2, "failed": 0}, second
                    repeat.rag._structured_evidence_index = None
                    reloaded = await asyncio.to_thread(repeat.rag._load_structured_evidence_index)
                    assert len(reloaded["image_gallery"]) == 4
                    assert calls["embedding"] == before, calls
                    # A second content list with the same source basename must
                    # fail before touching embeddings or document storage.
                    duplicate = inputs / "duplicate"
                    duplicate.mkdir()
                    (duplicate / "alpha_content_list.json").write_text("[]")
                    statuses_before = json.loads((storage / "kv_store_doc_status.json").read_text())
                    ambiguous = await repeat.insert_content_list_debug_v1(inputs)
                    assert ambiguous is None, ambiguous
                    assert calls["embedding"] == before, calls
                    assert json.loads((storage / "kv_store_doc_status.json").read_text()) == statuses_before
                    await repeat.rag.finalize_storages()
                    os.environ["BUILD_RAW_EVIDENCE_ONLY"] = "0"
                    for light_flag in ("0", "1"):
                        os.environ["LIGHT_BUILD_CHUNKS_ONLY"] = light_flag
                        try:
                            module.VLLMRAGIntegration()
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError("Raw index incorrectly accepted a different build profile")
                    assert calls["generation"] == 0, calls
                asyncio.run(check())
        ''')
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout[-7000:] + result.stderr[-7000:])


if __name__ == "__main__":
    unittest.main()
