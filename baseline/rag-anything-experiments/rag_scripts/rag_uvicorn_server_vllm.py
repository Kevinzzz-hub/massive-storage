"""
example shows how to:
1. Process documents with RAGAnything using MinerU parser
2. Perform pure text queries using aquery() method
3. Perform multimodal queries with specific multimodal content using aquery_with_multimodal() method
4. Handle different types of multimodal content (tables, equations) in queries
"""

import os
import sys
import asyncio
import logging
import logging.config
import math
import re
import unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from contextlib import asynccontextmanager
from itertools import cycle
from typing import Any, Optional
from datetime import datetime
import time
import httpx
import uvicorn
from startup_config import load_startup_config, log_effective_lightrag
from index_profiles import env_enabled, load_chunks_only_profile
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

CONFIG_SOURCE = load_startup_config()

# Support both the experiment modules and optional workspace service adapters.
sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from lightrag import QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug
# from lightrag.llm.ollama import ollama_embed
from raganything import RAGAnything, RAGAnythingConfig

import traceback

# =========================
# OpenAI-compatible 配置
# =========================
# API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "").rstrip("/")

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5-plus")
LLM_API_KEY = os.getenv("LLM_MODEL_API_KEY") or os.getenv(
    "LLM_BINDING_API_KEY", "api-key"
)
VLLM_API_KEY = os.getenv("VLLM_MODEL_API_KEY") or os.getenv(
    "VLLM_BINDING_API_KEY", "api-key"
)
VLLM_MODEL  = os.getenv("VLLM_MODEL", "qwen3.5-plus")
VLLM_BINDING_API_KEY = VLLM_API_KEY
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
EMBEDDING_BINDING_HOST = os.getenv("EMBEDDING_BINDING_HOST", "http://172.17.0.3:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_MODEL_API_KEY") or os.getenv(
    "EMBEDDING_BINDING_API_KEY", "api-key"
)
LLM_BINDING_API_KEY = LLM_API_KEY
RERANK_MODEL = os.getenv("RERANK_MODEL", "qwen3-rerank")

# 必须与你的 embedding 服务实际维度一致
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

# rerank 配置
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "3"))
RERANK_CANDIDATE_LIMIT = max(
    0, int(os.getenv("RERANK_CANDIDATE_LIMIT", "0"))
)
RERANK_ENDPOINT = os.getenv("RERANK_ENDPOINT", f"{BASE_URL}/rerank")
RERANK_API_KEY = os.getenv("RERANK_API_KEY", "1234")
REQUEST_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "300"))

VLLM_BINDING_HOST = os.getenv("VLLM_BINDING_HOST", "qwen3.5-plus")
LLM_BINDING_HOST = os.getenv("LLM_BINDING_HOST", "qwen3.5-plus")
CHUNK_TOPK = int(os.getenv("CHUNK_TOPK", 20))
ENTITY_TOPK = int(os.getenv("ENTITY_TOPK", 3))
QUERY_MAX_ENTITY_TOKENS = int(os.getenv("QUERY_MAX_ENTITY_TOKENS", "600"))
QUERY_MAX_RELATION_TOKENS = int(os.getenv("QUERY_MAX_RELATION_TOKENS", "600"))
QUERY_MAX_TOTAL_TOKENS = int(os.getenv("QUERY_MAX_TOTAL_TOKENS", "2500"))
QUERY_LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", os.getenv("OPENAI_TIMEOUT", "300")))
QUERY_MAX_TOKENS = int(os.getenv("QUERY_MAX_TOKENS", "512"))
QUERY_TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
QUERY_VLM_ENHANCED = os.getenv("QUERY_VLM_ENHANCED", "true").lower() == "true"
QUERY_MODE = os.getenv("QUERY_MODE", "mix").strip().lower()
QUERY_RESPONSE_TYPE = os.getenv("QUERY_RESPONSE_TYPE", "Single Paragraph").strip()
QUERY_USER_PROMPT = os.getenv("QUERY_USER_PROMPT", "").strip()
QUERY_ENABLE_RERANK = os.getenv("QUERY_ENABLE_RERANK", "true").lower() == "true"
QUERY_STRIP_GENERATED_MODAL_ANALYSIS = os.getenv(
    "QUERY_STRIP_GENERATED_MODAL_ANALYSIS", "true"
).lower() == "true"
QUERY_STRUCTURED_EVIDENCE_TOP_K = int(
    os.getenv("QUERY_STRUCTURED_EVIDENCE_TOP_K", "3")
)
QUERY_STRUCTURED_EVIDENCE_MAX_CHARS = int(
    os.getenv("QUERY_STRUCTURED_EVIDENCE_MAX_CHARS", "9000")
)
QUERY_PRELOAD_STRUCTURED_EVIDENCE = os.getenv(
    "QUERY_PRELOAD_STRUCTURED_EVIDENCE", "true"
).lower() == "true"
QUERY_PREWARM_MODEL_SERVICES = os.getenv(
    "QUERY_PREWARM_MODEL_SERVICES", "false"
).lower() == "true"
QUERY_STRUCTURED_SINGLE_IMAGE = os.getenv(
    "QUERY_STRUCTURED_SINGLE_IMAGE", "true"
).lower() == "true"
QUERY_MAX_VLM_IMAGES = int(os.getenv("QUERY_MAX_VLM_IMAGES", "0"))
OLLAMA_REASONING_EFFORT = os.getenv("OLLAMA_REASONING_EFFORT", "none")

SUPPORTED_QUERY_MODES = {"local", "global", "hybrid", "naive", "mix", "bypass"}
if QUERY_MODE not in SUPPORTED_QUERY_MODES:
    raise ValueError(
        f"Unsupported QUERY_MODE={QUERY_MODE!r}; expected one of "
        f"{sorted(SUPPORTED_QUERY_MODES)}"
    )

class Query(BaseModel):
    question: str = Field(..., min_length=1, max_length=20000)


def configure_logging():
    """Configure logging for the application."""
    log_dir = os.getenv("LOG_DIR", os.getcwd())
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.abspath(os.path.join(log_dir, datetime.now().strftime("rag_server_vllm_%H_%M_%d_%m_%Y.log")))

    log_max_bytes = int(os.getenv("LOG_MAX_BYTES", 10485760))
    log_backup_count = int(os.getenv("LOG_BACKUP_COUNT", 5))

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
                "app": {
                    "handlers": ["console", "file"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )

    logger.setLevel(logging.INFO)
    set_verbose_debug(os.getenv("VERBOSE", "false").lower() == "true")


app_logger = logging.getLogger("app")


async def _prewarm_model_services(rag: Any) -> dict[str, float]:
    """Warm embedding and generation endpoints without touching benchmark data."""

    durations: dict[str, float] = {}
    embedding_func = getattr(rag, "embedding_func", None)
    if embedding_func is not None:
        start = time.perf_counter()
        try:
            await embedding_func(["RAG service warmup"])
            durations["embedding"] = time.perf_counter() - start
        except Exception as exc:
            app_logger.warning("Embedding warmup failed; continuing: %s", exc)

    vision_model_func = getattr(rag, "vision_model_func", None)
    if vision_model_func is not None:
        start = time.perf_counter()
        try:
            await vision_model_func(
                "Reply only with OK.",
                system_prompt="This is a service warmup. Output only OK.",
                max_tokens=4,
                temperature=0,
            )
            durations["generation"] = time.perf_counter() - start
        except Exception as exc:
            app_logger.warning("Generation warmup failed; continuing: %s", exc)

    return durations

# Query timing statistics
_query_times: list[float] = []
_total_queries = 0


_RERANK_TERM_RE = re.compile(
    r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*|[\u0370-\u03ff]+|[\u4e00-\u9fff]+",
    re.IGNORECASE,
)
_RERANK_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by",
    "can", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "them", "these", "those", "to", "under", "was", "were",
    "what", "when", "where", "which", "with",
}


def _normalized_rerank_terms(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [
        term
        for term in _RERANK_TERM_RE.findall(normalized)
        if len(term) > 1 and term not in _RERANK_STOP_WORDS
    ]


def _limit_rerank_candidates(
    query: str, documents: list[str], limit: int, top_n: int
) -> tuple[list[str], list[int]]:
    """Limit candidates with a rank head plus lexical backfill.

    LightRAG round-robins vector, entity, and relation chunks before invoking
    the reranker.  The leading half preserves that diversified retrieval
    order; the other half is backfilled from all remaining candidates using
    rare query terms and adjacent phrases so exact late evidence is retained.
    """

    if limit <= 0:
        return documents, list(range(len(documents)))
    effective_limit = max(limit, top_n)
    if len(documents) <= effective_limit:
        return documents, list(range(len(documents)))

    head_count = min(effective_limit, max(top_n, effective_limit // 2))
    selected_indices = list(range(head_count))
    remaining_slots = effective_limit - head_count
    if remaining_slots <= 0:
        return documents[:effective_limit], list(range(effective_limit))

    query_terms = list(dict.fromkeys(_normalized_rerank_terms(query)))
    if not query_terms:
        return documents[:effective_limit], list(range(effective_limit))

    document_terms = [set(_normalized_rerank_terms(doc)) for doc in documents]
    document_frequency = {
        term: sum(term in terms for terms in document_terms)
        for term in query_terms
    }
    query_bigrams = list(zip(query_terms, query_terms[1:]))

    def lexical_score(index: int) -> tuple[float, int]:
        terms = document_terms[index]
        score = 0.0
        for term in query_terms:
            if term in terms:
                inverse_frequency = math.log(
                    (len(documents) + 1) / (document_frequency[term] + 1)
                ) + 1.0
                score += inverse_frequency * (1.0 + min(len(term), 12) / 12.0)
        joined_terms = " ".join(_normalized_rerank_terms(documents[index]))
        score += 1.5 * sum(
            f"{left} {right}" in joined_terms
            for left, right in query_bigrams
        )
        return score, -index

    lexical_indices = sorted(
        range(head_count, len(documents)),
        key=lexical_score,
        reverse=True,
    )[:remaining_slots]
    selected_indices.extend(lexical_indices)
    selected_indices.sort()
    return [documents[index] for index in selected_indices], selected_indices


async def qwen_rerank(
    query: str = None,
    documents: list[str] | None = None,
    docs: list[str] | None = None,
    top_n: int | None = None,
    **kwargs: Any,
) -> list[dict[str, float]]:
    """
    兼容 LightRAG 的 rerank 函数。

    返回格式严格对齐作者 generic_rerank_api:
    [
        {"index": int, "relevance_score": float},
        ...
    ]

    会自动忽略额外参数，例如：
    - max_tokens_per_doc
    - return_documents
    - enable_chunking
    """
    # 兼容不同调用方式
    top_n = RERANK_TOP_N
    input_docs = documents if documents is not None else docs
    print(f"QWEN_RERANKER = {top_n}")
    if not query or not input_docs:
        return []

    rerank_docs, original_indices = _limit_rerank_candidates(
        query,
        input_docs,
        RERANK_CANDIDATE_LIMIT,
        top_n,
    )
    if len(rerank_docs) < len(input_docs):
        app_logger.info(
            "Limited rerank candidates from %d to %d",
            len(input_docs),
            len(rerank_docs),
        )

    # LightRAG 可能会额外传这些参数，这里统一吞掉或复用
    max_tokens_per_doc = kwargs.pop("max_tokens_per_doc", None)
    _ = kwargs.pop("return_documents", None)
    _ = kwargs.pop("enable_chunking", None)
    _ = kwargs.pop("extra_body", None)

    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": rerank_docs,
    }

    if top_n is not None:
        payload["top_n"] = top_n

    headers = {
        "Authorization": f"Bearer {RERANK_API_KEY}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        resp = await client.post(
            RERANK_ENDPOINT,
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        response_json = resp.json()
    results = response_json.get("results", [])
    if not isinstance(results, list):
        results = []

    if not results:
        return []

    standardized_results = []
    for result in results:
        idx = result.get("index")
        score = result.get("relevance_score", 0.0)

        if isinstance(idx, int) and 0 <= idx < len(original_indices):
            standardized_results.append(
                {
                    "index": original_indices[idx],
                    "relevance_score": float(score),
                }
            )
    return standardized_results


async def init_rag(
    output_dir: str,
    working_dir: Optional[str] = None,
    parser: Optional[str] = None,
):
    try:
        config = RAGAnythingConfig(
            working_dir=working_dir or "./rag_storage_unidocbench_27_file",
            parser=parser,
            parser_output_dir=os.getenv("DOC_FILE_PATH", "./mineru-parsed"),
            raw_modal_indexing=load_chunks_only_profile(working_dir or "./rag_storage") == "raw",
            parse_method="auto",
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
            max_context_tokens=500,
        )

        # 定义 LLM 模型函数
        def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            history_messages = history_messages or []
            kwargs.pop("keyword_extraction", None)
            kwargs.setdefault("max_tokens", QUERY_MAX_TOKENS)
            kwargs.setdefault("temperature", QUERY_TEMPERATURE)
            kwargs.setdefault("reasoning_effort", OLLAMA_REASONING_EFFORT)
            return openai_complete_if_cache(
                LLM_MODEL,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=LLM_BINDING_API_KEY,
                base_url=LLM_BINDING_HOST,
                timeout=QUERY_LLM_TIMEOUT,
                # stream=True,
                **kwargs,
            )

        # 定义视觉模型函数用于图像处理
        def vision_model_func(
            prompt,
            system_prompt=None,
            history_messages=None,
            image_data=None,
            messages=None,
            **kwargs,
        ):
            history_messages = history_messages or []
            keyword_extraction = kwargs.pop("keyword_extraction", None)
            if keyword_extraction:
                kwargs["format"] = "json"
            kwargs.setdefault("max_tokens", QUERY_MAX_TOKENS)
            kwargs.setdefault("temperature", QUERY_TEMPERATURE)
            kwargs.setdefault("reasoning_effort", OLLAMA_REASONING_EFFORT)
            # leng = len(kwargs["input_tokens"])
            # print(f"LENGH = {leng}")
            # 如果提供了 messages 格式（用于多模态增强查询），直接使用
            if messages:
                return openai_complete_if_cache(
                    VLLM_MODEL,
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    api_key=VLLM_BINDING_API_KEY,
                    base_url=VLLM_BINDING_HOST,
                    **kwargs,
                )

            # 传统单图片格式
            elif image_data:
                msg_list = []
                if system_prompt:
                    msg_list.append({"role": "system", "content": str(system_prompt)})

                msg_list.append(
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
                    }
                )

                return openai_complete_if_cache(
                    VLLM_MODEL,
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=msg_list,
                    api_key=VLLM_BINDING_API_KEY,
                    base_url=VLLM_BINDING_HOST,
                    **kwargs,
                )

            # 纯文本格式
            else:
                return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

        if os.getenv("QUERY_CLOUD_GENERATION", "false").lower() in ("1", "true", "yes", "on"):
            from local_services.cloud_generation import CloudGeneration
            cloud_generation = CloudGeneration()
            local_llm_model_func = llm_model_func

            async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
                if kwargs.get("keyword_extraction"):
                    return await local_llm_model_func(
                        prompt, system_prompt=system_prompt,
                        history_messages=history_messages, **kwargs
                    )
                return await cloud_generation(
                    prompt, system_prompt=system_prompt,
                    history_messages=history_messages, **kwargs
                )

            vision_model_func = cloud_generation

        embedding_func = EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            # send_dimensions=False,
            max_token_size=8192,
            func=lambda texts: openai_embed.func(
                texts,
                model=EMBEDDING_MODEL,
                api_key=EMBEDDING_API_KEY,
                base_url=EMBEDDING_BINDING_HOST,
            ),
        )
        rag = RAGAnything(
            config=config,
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
            lightrag_kwargs={
                "rerank_model_func": qwen_rerank,
                }
        )

        # This server consumes an existing/pre-parsed index; MinerU is not
        # needed unless PDF parsing is explicitly requested.
        rag._parser_installation_checked = True
        init_result = await rag._ensure_lightrag_initialized()
        if not init_result.get("success") or rag.lightrag is None:
            raise RuntimeError(f"LightRAG initialization failed: {init_result}")
        log_effective_lightrag(rag, CONFIG_SOURCE, app_logger)
        return rag

    except Exception as e:
        app_logger.exception("Error processing with RAG: %s", str(e))
        raise
        
@asynccontextmanager
async def lifespan(app: FastAPI):
    # The index is large; initialize it once and reuse the same RAG instance.
    storage_dir = os.getenv("RAG_STORAGE", "./rag_storage")
    profile = load_chunks_only_profile(storage_dir)
    if env_enabled("BUILD_RAW_EVIDENCE_ONLY") and profile != "raw":
        raise RuntimeError("Raw-evidence configuration requires an index built with BUILD_RAW_EVIDENCE_ONLY=1")
    if profile is not None:
        if QUERY_MODE != "naive":
            raise RuntimeError(
                f"Chunks-only index requires QUERY_MODE=naive; got {QUERY_MODE!r}"
            )
    app_logger.info("Loading RAG storage from %s", storage_dir)
    rag = await init_rag(
        os.getenv("OUTPUT_DIR", "./output"),
        storage_dir,
        os.getenv("PARSER", "mineru"),
    )
    if QUERY_PRELOAD_STRUCTURED_EVIDENCE:
        preload_start = time.perf_counter()
        evidence_index = await asyncio.to_thread(
            rag._load_structured_evidence_index
        )
        app_logger.info(
            "Preloaded %d structured and %d raw-text candidates in %.3fs",
            len(evidence_index["candidates"]),
            len(evidence_index["text_candidates"]),
            time.perf_counter() - preload_start,
        )
    if QUERY_PREWARM_MODEL_SERVICES:
        warmup_durations = await _prewarm_model_services(rag)
        app_logger.info(
            "Model service warmup completed: %s",
            ", ".join(
                f"{name}={duration:.3f}s"
                for name, duration in warmup_durations.items()
            )
            or "no endpoint succeeded",
        )
    app.state.rag = rag
    app.state.rag_services = [rag]
    app.state.service_pool = cycle(app.state.rag_services)
    # Gallery/visual assembly uses per-instance request state. Keep raw-index
    # requests isolated until that state is made local to each query.
    app.state.raw_query_lock = asyncio.Lock() if profile == "raw" else None
    try:
        yield
    finally:
        app.state.rag = None
        app.state.rag_services = None
        app.state.raw_query_lock = None


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/query")
async def query_endp(q: Query, request: Request):
    global _total_queries
    rag = next(app.state.service_pool)
    app_logger.info("Got query: %s", q.question)

    start_time = time.perf_counter()
    try:
        async def execute_query():
            return await rag.aquery(
                q.question,
                mode=QUERY_MODE,
                top_k=ENTITY_TOPK,
                chunk_top_k=CHUNK_TOPK,
                max_entity_tokens=QUERY_MAX_ENTITY_TOKENS,
                max_relation_tokens=QUERY_MAX_RELATION_TOKENS,
                max_total_tokens=QUERY_MAX_TOTAL_TOKENS,
                response_type=QUERY_RESPONSE_TYPE,
                user_prompt=QUERY_USER_PROMPT or None,
                enable_rerank=QUERY_ENABLE_RERANK,
                strip_generated_modal_analysis=QUERY_STRIP_GENERATED_MODAL_ANALYSIS,
                structured_evidence_top_k=QUERY_STRUCTURED_EVIDENCE_TOP_K,
                structured_evidence_max_chars=QUERY_STRUCTURED_EVIDENCE_MAX_CHARS,
                structured_single_image=QUERY_STRUCTURED_SINGLE_IMAGE,
                max_vlm_images=QUERY_MAX_VLM_IMAGES,
                vlm_enhanced=QUERY_VLM_ENHANCED,
            )

        query_lock = getattr(app.state, "raw_query_lock", None)
        if query_lock is not None:
            async with query_lock:
                res = await execute_query()
        else:
            res = await execute_query()
        elapsed = time.perf_counter() - start_time
        _query_times.append(elapsed)
        _total_queries += 1
        avg_time = sum(_query_times) / len(_query_times)
        app_logger.info("Query completed in %.3fs (avg: %.3fs over %d queries)", elapsed, avg_time, _total_queries)
        return {"answer": res, "query_time_s": round(elapsed, 3), "avg_query_time_s": round(avg_time, 3), "total_queries": _total_queries}
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        app_logger.exception("Query failed after %.3fs", elapsed)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}") from e


def run_server():
    module_name = os.path.basename(__file__).split(".")[0]
    app_logger.info("Executing app: %s", module_name)
    uvicorn.run(
        f"{module_name}:app",
        host=os.getenv("RAG_IP", "127.0.0.1"),
        port=int(os.getenv("RAG_PORT", "8080")),
    )


def main():
    configure_logging()
    run_server()


if __name__ == "__main__":
    main()
