"""OpenAI-style rerank service backed by BAAI/bge-reranker-v2-m3.

This is a real cross-encoder service: every query/document pair is scored by
the official Transformer checkpoint.  It intentionally exposes only the
small API surface consumed by the competition baseline.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))
BATCH_SIZE = max(1, int(os.getenv("RERANK_BATCH_SIZE", "4")))
NORMALIZE = os.getenv("RERANK_NORMALIZE", "true").lower() == "true"
SORT_BY_LENGTH = os.getenv("RERANK_SORT_BY_LENGTH", "false").lower() == "true"
MODEL_CACHE = os.getenv("RERANK_MODEL_CACHE") or None
NUM_THREADS = max(0, int(os.getenv("RERANK_NUM_THREADS", "0")))
NUM_INTEROP_THREADS = max(
    0, int(os.getenv("RERANK_NUM_INTEROP_THREADS", "0"))
)

logging.basicConfig(
    level=os.getenv("RERANK_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("bge-reranker")


class RerankRequest(BaseModel):
    model: str | None = None
    query: str = Field(..., min_length=1)
    documents: list[str] = Field(..., min_length=1)
    top_n: int | None = Field(default=None, ge=1)
    return_documents: bool = False


class Runtime:
    tokenizer: Any = None
    model: Any = None


runtime = Runtime()
inference_lock = asyncio.Lock()


def configure_cpu_threads() -> None:
    """Apply optional host-specific PyTorch CPU thread limits.

    Zero preserves PyTorch defaults, which is the safest portable behavior.
    The optimized local profile pins values measured on the current host.
    """

    if NUM_INTEROP_THREADS > 0:
        try:
            torch.set_num_interop_threads(NUM_INTEROP_THREADS)
        except RuntimeError as exc:
            logger.warning("Could not set PyTorch inter-op threads: %s", exc)
    if NUM_THREADS > 0:
        torch.set_num_threads(NUM_THREADS)
    logger.info(
        "PyTorch CPU threads: intra-op=%d inter-op=%d",
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
    )


def load_model() -> None:
    configure_cpu_threads()
    logger.info("Loading %s on CPU", MODEL_NAME)
    runtime.tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        cache_dir=MODEL_CACHE,
    )
    runtime.model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        cache_dir=MODEL_CACHE,
    )
    runtime.model.to("cpu")
    runtime.model.eval()
    logger.info("Model ready")


def score_pairs(query: str, documents: list[str]) -> list[float]:
    if SORT_BY_LENGTH:
        pairs = [[query, document] for document in documents]
        encoded = runtime.tokenizer(
            pairs,
            padding=False,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        # Python's stable sort preserves input order for equal token lengths.
        ordered_indices = sorted(
            range(len(documents)),
            key=lambda index: len(encoded["input_ids"][index]),
        )
        scores = [0.0] * len(documents)
        for offset in range(0, len(documents), BATCH_SIZE):
            batch_indices = ordered_indices[offset : offset + BATCH_SIZE]
            features = [
                {key: values[index] for key, values in encoded.items()}
                for index in batch_indices
            ]
            inputs = runtime.tokenizer.pad(
                features,
                padding=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = runtime.model(**inputs, return_dict=True).logits.view(-1).float()
            raw_scores = logits.cpu().tolist()
            if NORMALIZE:
                raw_scores = [1.0 / (1.0 + math.exp(-value)) for value in raw_scores]
            for index, value in zip(batch_indices, raw_scores):
                scores[index] = float(value)
        return scores

    scores: list[float] = []
    for offset in range(0, len(documents), BATCH_SIZE):
        batch = documents[offset : offset + BATCH_SIZE]
        pairs = [[query, document] for document in batch]
        inputs = runtime.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = runtime.model(**inputs, return_dict=True).logits.view(-1).float()
        raw_scores = logits.cpu().tolist()
        if NORMALIZE:
            raw_scores = [1.0 / (1.0 + math.exp(-value)) for value in raw_scores]
        scores.extend(float(value) for value in raw_scores)
    return scores

@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(load_model)
    yield
    runtime.model = None
    runtime.tokenizer = None


app = FastAPI(title="BGE Reranker", version="1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if runtime.model is not None else "loading",
        "model": MODEL_NAME,
        "device": "cpu",
        "max_length": MAX_LENGTH,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
    }


@app.post("/v1/rerank")
async def rerank(request: RerankRequest) -> dict[str, Any]:
    if runtime.model is None or runtime.tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

    top_n = min(request.top_n or len(request.documents), len(request.documents))
    async with inference_lock:
        scores = await asyncio.to_thread(
            score_pairs,
            request.query,
            request.documents,
        )

    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_n]
    results: list[dict[str, Any]] = []
    for index, score in ranked:
        item: dict[str, Any] = {
            "index": index,
            "relevance_score": score,
        }
        if request.return_documents:
            item["document"] = {"text": request.documents[index]}
        results.append(item)

    return {
        "id": "bge-rerank",
        "model": MODEL_NAME,
        "results": results,
        "usage": {"total_tokens": 0},
    }

