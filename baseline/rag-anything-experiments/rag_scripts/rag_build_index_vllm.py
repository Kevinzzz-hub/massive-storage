"""
vLLM Integration Example with RAG-Anything

This example demonstrates how to integrate vLLM with RAG-Anything for
high-throughput document processing and querying using locally or remotely
served models.

vLLM provides an OpenAI-compatible API server with continuous batching,
PagedAttention, and optimized inference — ideal for production RAG workloads.

Requirements:
- vLLM serving a model (see: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)
- OpenAI Python package: pip install openai
- RAG-Anything installed: pip install raganything

Start vLLM (example):
    # Chat / completion model
    vllm serve Qwen/Qwen2.5-72B-Instruct --tensor-parallel-size 4

    # Embedding model (separate process, different port)
    vllm serve BAAI/bge-m3 --task embedding --port 8001

Environment Setup:
Create a .env file with:
LLM_BINDING=vllm
LLM_MODEL=Qwen/Qwen2.5-72B-Instruct
LLM_BINDING_HOST=http://10.246.98.82:8000/v1
LLM_BINDING_API_KEY=token-abc123
EMBEDDING_BINDING=vllm
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_BINDING_HOST=http://10.246.98.82:8001/v1
EMBEDDING_BINDING_API_KEY=token-abc123
"""

import os
import inspect
from types import MethodType
import uuid
import asyncio
from typing import List, Dict, Optional
from startup_config import load_startup_config, log_effective_lightrag
from index_profiles import env_enabled, chunks_only_marker, validate_build_profile
from openai import AsyncOpenAI
import logging
import logging.config
from pathlib import Path
import json
from collections import Counter
from compact_graph_extraction import activate_compact_graph_extraction
# Load environment variables
import time
CONFIG_SOURCE = load_startup_config()

# RAG-Anything imports
from raganything import RAGAnything, RAGAnythingConfig
from raganything.utils import separate_content
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug
from lightrag.llm.openai import openai_complete_if_cache
from typing import Optional, List, Dict

# Benchmark results directory
BENCHMARK_NAME = os.getenv("BENCHMARK_NAME", "bench_output")
BENCHMARK_RESULTS_DIR = f"{BENCHMARK_NAME}_results"

# vLLM configuration from environment variables
LLM_BASE_URL = os.getenv("LLM_BINDING_HOST", "http://10.246.98.82:8000/v1")
LLM_MODEL_NAME = os.getenv("LLM_MODEL", "Qwen2.5-7B-Instruct")
LLM_API_KEY = os.getenv("LLM_MODEL_API_KEY", "token-abc123")
VLLM_MODEL_NAME = os.getenv("VLLM_MODEL", "Qwen3/Qwen3-VL-8B-Instruct")
VLLM_BASE_URL = os.getenv("VLLM_BINDING_HOST", "http://10.246.98.82:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_MODEL_API_KEY", "dummy")

LLM_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
LLM_EMBED_BASE_URL = os.getenv("EMBEDDING_BINDING_HOST", "http://10.246.98.82:8001/v1")
LLM_EMBED_API_KEY = os.getenv("EMBEDDING_MODEL_API_KEY", "token-abc123")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
EMBEDDING_SEND_DIM = os.getenv("EMBEDDING_SEND_DIM", "false").lower() == "true"
OLLAMA_REASONING_EFFORT = os.getenv("OLLAMA_REASONING_EFFORT", "none")
max_concurrent_files = os.getenv("MAX_CONCURRENT_FILES", 1)
workers = int(os.getenv("WORKERS", 2))
doc_file_path = os.getenv("DOC_FILE_PATH", "/home/RAG-Anything/UniDoc-Bench/test_stucked_files")
BUILD_EMBEDDING_METRICS = {"requests": 0, "texts": 0, "seconds": 0.0}

def configure_logging():
    """Configure logging for the application"""
    # Get log directory path from environment variable or use current directory
    log_dir = os.getenv("LOG_DIR", os.getcwd())
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = os.path.abspath(os.path.join(log_dir, f"raganything_vllm_unidocbench_{timestamp}.log"))

    os.makedirs(os.path.dirname(log_dir), exist_ok=True)

    # Get log file max size and backup count from environment variables
    log_max_bytes = int(os.getenv("LOG_MAX_BYTES", 10485760))  # Default 10MB
    log_backup_count = int(os.getenv("LOG_BACKUP_COUNT", 5))  # Default 5 backups

    logging.config.dictConfig(
            {
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {
                    "default": {
                        "format": "%(levelname)s: %(message)s",
                        },
                    "detailed": {
                        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                        },
                    },
                "handlers": {
                    "console": {
                        "formatter": "default",
                        "class": "logging.StreamHandler",
                        "stream": "ext://sys.stderr",
                        },
                    "file": {
                        "formatter": "detailed",
                        "class": "logging.handlers.RotatingFileHandler",
                        "filename": log_file_path,
                        "maxBytes": log_max_bytes,
                        "backupCount": log_backup_count,
                        "encoding": "utf-8",
                        },
                    },
                "loggers": {
                    "lightrag": {
                        "handlers": ["console", "file"],
                        "level": "INFO",
                        "propagate": False,
                        },
                    },
                }
            )

    # Set the logger level to INFO
    logger.setLevel(logging.INFO)
    # Enable verbose debug if needed
    set_verbose_debug(os.getenv("VERBOSE", "false").lower() == "true")

# app_logger = logging.getLogger("build_npu")

async def llm_model_func(
    prompt: str,
    system_prompt: Optional[str] = None,
    history_messages: List[Dict] = None,
    **kwargs,
) -> str:
    """Top-level LLM function for LightRAG (pickle-safe).

    Uses openai_complete_if_cache since vLLM exposes an OpenAI-compatible API.
    """
    kwargs.setdefault("reasoning_effort", OLLAMA_REASONING_EFFORT)
    return await openai_complete_if_cache(
        model=LLM_MODEL_NAME,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        timeout=1200,
        **kwargs,
    )

async def vision_model_func(
    prompt: str,
    system_prompt: Optional[str] = None,
    history_messages: List[Dict] = None,
    image_data: Optional[str] = None,
    **kwargs,
) -> str:
    """Top-level VLM function for LightRAG.

    If image_data is provided, send a multimodal request to the vLLM
    OpenAI-compatible server. Otherwise, fall back to the normal text LLM.
    """
    history_messages = history_messages or []
    kwargs.setdefault("reasoning_effort", OLLAMA_REASONING_EFFORT)

    if image_data:
        messages = [
            {"role": "system", "content": system_prompt} if system_prompt else None,
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}"
                        },
                    },
                ],
            },
        ]

        # 过滤掉 None
        messages = [m for m in messages if m is not None]

        return await openai_complete_if_cache(
            model=VLLM_MODEL_NAME,
            prompt="",
            system_prompt=None,
            history_messages=[],
            messages=messages,
            api_key=VLLM_API_KEY,
            base_url=VLLM_BASE_URL,
            timeout=1200,
            **kwargs,
        )
    else:
        return await llm_model_func(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            **kwargs,
        )


async def vllm_embedding_async(texts: List[str]) -> List[List[float]]:
    """Top-level embedding function for LightRAG (pickle-safe).

    Connects to vLLM's embedding endpoint (may run on a separate port).
    """
    from lightrag.llm.openai import openai_embed

    BUILD_EMBEDDING_METRICS["requests"] += 1
    BUILD_EMBEDDING_METRICS["texts"] += len(texts)
    start = time.perf_counter()
    try:
        embeddings = await openai_embed.func(
            texts=texts,
            model=LLM_EMBED_MODEL,
            base_url=LLM_EMBED_BASE_URL,
            api_key=LLM_EMBED_API_KEY,
        )
    finally:
        BUILD_EMBEDDING_METRICS["seconds"] += time.perf_counter() - start
    return embeddings


class VLLMRAGIntegration:
    """Integration class for vLLM with RAG-Anything."""

    def __init__(self):
        self.raw_evidence = env_enabled("BUILD_RAW_EVIDENCE_ONLY")
        self.chunks_only = self.raw_evidence or env_enabled("LIGHT_BUILD_CHUNKS_ONLY")
        self.raw_bulk_insert = env_enabled("BUILD_RAW_BULK_INSERT")
        if self.raw_bulk_insert and not self.raw_evidence:
            raise RuntimeError("Raw bulk insertion requires BUILD_RAW_EVIDENCE_ONLY=1")
        self.generation_calls = 0
        # vLLM configuration using standard LLM_BINDING variables
        self.base_url = os.getenv("VLLM_BINDING_HOST", "http://10.246.98.82:22000/v1")
        self.api_key = os.getenv("VLLM_BINDING_API_KEY", "token-abc123")
        self.model_name = os.getenv("VLLM_MODEL", "Qwen3/Qwen3-VL-8B-Instruct")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        self.embedding_base_url = os.getenv(
            "EMBEDDING_BINDING_HOST", "http://10.246.98.82:8800/v1"
        )
        self.embedding_api_key = os.getenv("EMBEDDING_BINDING_API_KEY", "token-abc123")

        # RAG-Anything configuration
        # Use a fresh working directory each run to avoid legacy doc_status schema conflicts
        self.config = RAGAnythingConfig(
            working_dir=os.getenv("RAG_STORAGE", "./rag_storage_vllm"), # "./rag_storage_vllm",
            parser_output_dir=doc_file_path,
            parser="mineru",
            parse_method="auto",
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
            raw_modal_indexing=self.raw_evidence,
            max_concurrent_files=max_concurrent_files,
        )
        print(f"📁 Using working_dir: {self.config.working_dir}")
        self.light_marker = Path(self.config.working_dir) / "chunks_only_index.json"
        validate_build_profile(
            self.config.working_dir, chunks_only=self.chunks_only,
            raw_modal=self.raw_evidence,
        )

        self.compact_graph = env_enabled("BUILD_COMPACT_GRAPH_DESCRIPTIONS")
        self.compact_marker = Path(self.config.working_dir) / "compact_graph_extraction.json"
        if self.compact_graph and self.chunks_only:
            raise RuntimeError("Compact graph and chunks-only build profiles are mutually exclusive")
        self.existing_compact_profile = None
        if self.compact_marker.exists():
            self.existing_compact_profile = json.loads(self.compact_marker.read_text(encoding="utf-8"))
            if (self.existing_compact_profile.get("schema") != 1 or
                    self.existing_compact_profile.get("mode") != "compact_graph_descriptions"):
                raise RuntimeError("Invalid compact graph storage marker")
        if self.compact_graph:
            storage = Path(self.config.working_dir)
            if storage.exists() and any(storage.iterdir()) and not self.compact_marker.exists():
                raise RuntimeError("Compact graph build requires fresh or matching marked storage")
        elif self.compact_marker.exists():
            raise RuntimeError("Storage uses compact graph extraction; enable its build flag to continue")

        self.rag = None

    def _build_processed_file_set(self) -> set:
        """Build a set of processed file_path values from kv_store_doc_status.json."""
        processed_files = set()
        try:
            status_file = Path(self.config.working_dir) / "kv_store_doc_status.json"
            if not status_file.exists():
                print(f"⚠️ Status file not found: {status_file}")
                return processed_files

            with open(status_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                print(f"⚠️ Invalid status file format: {status_file}")
                return processed_files

            for _, item in data.items():
                if not isinstance(item, dict):
                    continue
                status = item.get("status")
                error_msg = item.get("error_msg", "")
                duplicate_failure = status == "failed" and (
                    "Identical content already exists" in error_msg
                    or "File name already exists" in error_msg
                )
                if (
                    (status == "processed" or duplicate_failure)
                    and item.get("file_path")
                ):
                    processed_files.add(item["file_path"])

            return processed_files

        except Exception as e:
            print(f"⚠️ Failed to load processed file set: {e}")
            return processed_files

    def embedding_func_factory(self):
        """Create a completely serializable embedding function."""
        return EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            max_token_size=8192,  # bge-m3 context length
            send_dimensions=EMBEDDING_SEND_DIM,
            model_name=LLM_EMBED_MODEL,
            func=vllm_embedding_async,
        )

    async def initialize_rag(self):
        """Initialize RAG-Anything with vLLM functions."""
        print("Initializing RAG-Anything with vLLM...")

        try:
            async def forbid_build_generation(*args, **kwargs):
                self.generation_calls += 1
                raise RuntimeError("Raw-evidence build must not call an LLM or vision model")

            compact_profile = (
                activate_compact_graph_extraction() if self.compact_graph else None
            )
            if self.existing_compact_profile is not None and compact_profile is not None:
                if any(self.existing_compact_profile.get(key) != value
                       for key, value in compact_profile.items()):
                    raise RuntimeError("Compact graph storage marker does not match this profile")
            self.rag = RAGAnything(
                config=self.config,
                llm_model_func=forbid_build_generation if self.raw_evidence else llm_model_func,
                vision_model_func=forbid_build_generation if self.raw_evidence else vision_model_func,
                embedding_func=self.embedding_func_factory(),
                lightrag_kwargs={
                    "llm_model_max_async": int(os.getenv("BUILD_LLM_MAX_ASYNC", os.getenv("MAX_ASYNC", "4"))),
                    "embedding_batch_num": int(os.getenv("BUILD_EMBEDDING_BATCH_NUM", os.getenv("EMBEDDING_BATCH_NUM", "32" if self.raw_evidence else "10"))),
                    "embedding_func_max_async": int(os.getenv("BUILD_EMBEDDING_MAX_ASYNC", os.getenv("EMBEDDING_FUNC_MAX_ASYNC", "8"))),
                },
            )

            # Content lists were already generated by MinerU. Building from
            # them does not require the MinerU CLI to be installed locally.
            self.rag._parser_installation_checked = True

            # Compatibility: avoid writing unknown field 'multimodal_processed' to LightRAG doc_status
            async def _noop_mark_multimodal(doc_id: str):
                return None

            self.rag._mark_multimodal_processing_complete = _noop_mark_multimodal

            init_result = await self.rag._ensure_lightrag_initialized()
            if not init_result.get("success") or self.rag.lightrag is None:
                raise RuntimeError(f"LightRAG initialization failed: {init_result}")
            if self.chunks_only:
                extraction = type(self.rag.lightrag)._process_extract_entities
                required = ("self", "chunk", "pipeline_status", "pipeline_status_lock")
                if tuple(inspect.signature(extraction).parameters) != required:
                    raise RuntimeError("LightRAG extraction signature changed; chunks-only mode is unsupported")

                async def skip_graph_extraction(_self, chunk, pipeline_status=None, pipeline_status_lock=None):
                    return []

                self.rag.lightrag._process_extract_entities = MethodType(
                    skip_graph_extraction, self.rag.lightrag
                )
                self.rag._chunks_only_index = True
                self.light_marker.parent.mkdir(parents=True, exist_ok=True)
                self.light_marker.write_text(
                    json.dumps(chunks_only_marker(raw_modal=self.raw_evidence)),
                    encoding="utf-8",
                )
                print("🧩 Chunks-only index enabled; graph extraction skipped, use QUERY_MODE=naive")
                if self.raw_evidence:
                    print("⚡ Raw-evidence build enabled; all LLM/VLM generation is forbidden")
            if compact_profile is not None:
                self.compact_marker.parent.mkdir(parents=True, exist_ok=True)
                self.compact_marker.write_text(
                    json.dumps({"schema": 1, "mode": "compact_graph_descriptions",
                                "query_mode": "mix", **compact_profile}),
                    encoding="utf-8",
                )
                print("Compact graph description extraction enabled")
            log_effective_lightrag(self.rag, CONFIG_SOURCE, logger)
            print("✅ RAG-Anything initialized successfully!")
            return True
        except Exception as e:
            print(f"❌ RAG initialization failed: {str(e)}")
            return False

    async def _insert_raw_bulk(self, json_files, processed_file_set):
        """Build the same raw evidence with one native cross-document upsert."""
        prepared = []
        skipped = 0
        try:
            for number, json_file in enumerate(json_files, 1):
                file_ref = json_file.stem.replace("_content_list", "") + ".pdf"
                if file_ref in processed_file_set:
                    skipped += 1
                    continue
                content_list = json.loads(json_file.read_text(encoding="utf-8"))
                document = await self.rag._prepare_raw_bulk_document(content_list, file_ref)
                prepared.append(document)
                print(f"🧩 Prepared [{number}/{len(json_files)}] {file_ref}: {len(document['chunks'])} chunks")
            committed = await self.rag._commit_raw_bulk_documents(prepared)
            result = {
                "total": len(json_files), "success": committed["success"],
                "skipped": skipped + committed["skipped"], "failed": committed["failed"],
            }
            print(f"🧩 Raw bulk summary: {result}")
            return result
        except Exception as exc:
            print(f"❌ Raw bulk build incomplete: {exc}")
            return {"total": len(json_files), "success": 0,
                    "skipped": skipped, "failed": len(json_files) - skipped}

    async def insert_content_list_debug_v1(self, path):
        if not self.rag:
            print("❌ RAG not initialized")
            return

        try:
            path = Path(path)
            json_files = sorted(path.rglob("*_content_list.json"))
            if not json_files:
                print(f"⚠️ No *_content_list.json files found under: {path}")
                return {"total": 0, "success": 0, "skipped": 0, "failed": 0}

            if self.raw_evidence:
                source_names = Counter(json_file.stem for json_file in json_files)
                duplicate_names = sorted(name for name, count in source_names.items() if count > 1)
                if duplicate_names:
                    raise ValueError(
                        "Raw source filenames must be unique across input directories: "
                        + ", ".join(duplicate_names)
                    )

            processed_file_set = self._build_processed_file_set()

            if self.raw_bulk_insert:
                return await self._insert_raw_bulk(json_files, processed_file_set)

            total_files = len(json_files)
            success_count = 0
            fail_count = 0
            skipped_count = 0
            total_start = time.time()

            global_type_counter = Counter()
            global_item_count = 0

            print(f"\n📥 Insert content list started")
            print(f"📁 Root path       : {path}")
            print(f"📄 Total json files: {total_files}")
            print(f"✅ Already processed files in status store: {len(processed_file_set)}\n")

            for idx, json_file in enumerate(json_files, start=1):
                doc_id = None
                file_start = time.time()
                print("=" * 80)
                print(f"🔄 Processing [{idx}/{total_files}]")
                print(f"📄 File: {json_file.name}")

                try:
                    file_ref = json_file.stem.replace("_content_list", "")
                    pdf_file_name = f"{file_ref}.pdf"

                    if pdf_file_name in processed_file_set:
                        skipped_count += 1
                        elapsed = time.time() - file_start
                        print(f"⏭️ Skipped [{idx}/{total_files}] {json_file.name}")
                        print(f"📌 Reason: already processed")
                        print(f"📄 file_path: {pdf_file_name}")
                        print(f"⏱️ File time: {elapsed:.2f}s")
                        continue

                    with open(json_file, "r", encoding="utf-8") as f:
                        content_list = json.load(f)

                    type_counter = Counter(item.get("type", "UNKNOWN") for item in content_list)

                    num_items = len(content_list)
                    global_type_counter.update(type_counter)
                    global_item_count += num_items

                    print(f"🧩 Content items: {num_items}")
                    print("📊 Type distribution:")
                    for t, c in type_counter.items():
                        print(f"   - {t:<12}: {c}")

                    doc_id = (
                        self.rag._generate_raw_source_doc_id(content_list, pdf_file_name)
                        if self.raw_evidence else (
                            self.rag._generate_content_based_doc_id(content_list)
                            if self.chunks_only else None
                        )
                    )
                    await self.rag.insert_content_list(
                        content_list=content_list,
                        file_path=pdf_file_name,
                        display_stats=True,
                    )
                    if self.chunks_only:
                        status = await self.rag.lightrag.doc_status.get_by_id(doc_id)
                        ids = status.get("chunks_list", []) if status else []
                        state = getattr(status.get("status"), "value", status.get("status")) if status else None
                        if state != "processed" or not ids or status.get("chunks_count") != len(ids):
                            raise RuntimeError(f"Chunks-only insertion incomplete: doc status={status}")
                        chunks = []
                        for chunk_id in ids:
                            chunk = await self.rag.lightrag.text_chunks.get_by_id(chunk_id)
                            if not chunk:
                                raise RuntimeError(f"Chunks-only insertion missing text chunk {chunk_id}")
                            if self.raw_evidence and (
                                chunk.get("file_path") != pdf_file_name or
                                chunk.get("full_doc_id") != doc_id
                            ):
                                raise RuntimeError(f"Raw chunk source mismatch: {chunk_id}")
                            chunks.append(chunk)
                        _, modal_items = separate_content(content_list)
                        modal_chunks = sum(bool(chunk.get("is_multimodal")) for chunk in chunks)
                        if modal_chunks != len(modal_items):
                            raise RuntimeError(
                                f"Chunks-only multimodal incomplete: {modal_chunks}/{len(modal_items)} chunks"
                            )
                        print(
                            f"🧩 Verified {len(ids)} searchable chunks, "
                            f"{modal_chunks}/{len(modal_items)} modal for {pdf_file_name}"
                        )

                    elapsed = time.time() - file_start
                    success_count += 1
                    print(f"✅ Done [{idx}/{total_files}] {json_file.name}")
                    print(f"📄 file_path: {pdf_file_name}")
                    print(f"⏱️ File time: {elapsed:.2f}s")

                except Exception as e:
                    if self.chunks_only and "doc_id" in locals() and doc_id:
                        status = await self.rag.lightrag.doc_status.get_by_id(doc_id)
                        if status:
                            await self.rag.lightrag.doc_status.upsert({
                                doc_id: {**status, "status": "failed", "error_msg": str(e)}
                            })
                            await self.rag.lightrag.doc_status.index_done_callback()
                    elapsed = time.time() - file_start
                    fail_count += 1
                    print(f"❌ Failed [{idx}/{total_files}] {json_file.name}")
                    print(f"⏱️ File time: {elapsed:.2f}s")
                    print(f"Error: {e}")

            total_elapsed = time.time() - total_start

            print("\n" + "=" * 80)
            print("📊 Insert content list summary")
            print(f"Total files : {total_files}")
            print(f"Success     : {success_count}")
            print(f"Skipped     : {skipped_count}")
            print(f"Failed      : {fail_count}")
            print(f"Total items : {global_item_count}")
            print(f"Total time  : {total_elapsed:.2f}s")
            if total_files > 0:
                print(f"Avg/file    : {total_elapsed / total_files:.2f}s")

            print("\n📊 Global type distribution:")
            for t, c in global_type_counter.items():
                ratio = c / global_item_count if global_item_count > 0 else 0
                print(f"   - {t:<12}: {c} ({ratio:.2%})")

            print("=" * 80)

            return {
                "total": total_files,
                "success": success_count,
                "skipped": skipped_count,
                "failed": fail_count,
            }

        except Exception as e:
            print(f"❌ Insert content failed: {str(e)}")
            return None


async def main():
    """Main example function."""
    print("=" * 70)
    print("vLLM + RAG-Anything Integration Example")
    print("=" * 70)
    # 日志
    configure_logging()

    # Track build time
    build_start_time = time.time()

    # Initialize integration
    integration = VLLMRAGIntegration()

    # Initialize RAG
    if not await integration.initialize_rag():
        return False

    # insert content list
    build_summary = await integration.insert_content_list_debug_v1(path=doc_file_path)
    if build_summary is None:
        return False
    if build_summary["failed"]:
        print(
            f"❌ Build incomplete: {build_summary['failed']} document(s) failed; "
            "timing was not updated."
        )
        return False
    if integration.raw_evidence and integration.generation_calls:
        print("❌ Raw build attempted model generation; timing was not updated.")
        return False

    cache_start = time.perf_counter()
    integration.rag._structured_evidence_index = None
    evidence_index = await asyncio.to_thread(
        integration.rag._load_structured_evidence_index
    )
    print(
        "🧭 Structured evidence cache ready: "
        f"{len(evidence_index['candidates'])} structured, "
        f"{len(evidence_index['text_candidates'])} raw-text candidates "
        f"in {time.perf_counter() - cache_start:.2f}s"
    )
    if build_summary["success"] == 0:
        print("ℹ️ No new documents were built; existing build timing was not updated.")
        return True

    # Calculate and save build time
    build_time = time.time() - build_start_time
    build_metrics = {
        "schema": 1,
        "profile": "raw_evidence" if integration.raw_evidence else ("chunks_only" if integration.chunks_only else "full_graph"),
        "build_seconds": build_time,
        "generation_calls": integration.generation_calls if integration.raw_evidence else None,
        "raw_bulk_insert": integration.raw_bulk_insert,
        "embedding": dict(BUILD_EMBEDDING_METRICS),
        "embedding_seconds_kind": "sum_of_request_durations_not_wall_time",
        "documents": build_summary,
        "structured_candidates": len(evidence_index["candidates"]),
        "raw_text_candidates": len(evidence_index["text_candidates"]),
        "source_images": len(evidence_index.get("image_gallery", [])),
    }
    (Path(integration.config.working_dir) / "build_metrics.json").write_text(
        json.dumps(build_metrics, indent=2), encoding="utf-8",
    )

    # Ensure results directory exists
    os.makedirs(BENCHMARK_RESULTS_DIR, exist_ok=True)

    # Save or update timings.json
    timings_file = os.path.join(BENCHMARK_RESULTS_DIR, "timings.json")
    timings = {}
    if os.path.exists(timings_file):
        with open(timings_file, "r") as f:
            timings = json.load(f)

    timings["build_time"] = round(build_time, 2)

    with open(timings_file, "w") as f:
        json.dump(timings, f, indent=2)

    print(f"\n⏱️ Total build time: {build_time:.2f}s")
    print(f"📝 Build time saved to: {timings_file}")

    return True


if __name__ == "__main__":
    print("🚀 Starting vLLM integration")
    success = asyncio.run(main())

    exit(0 if success else 1)
