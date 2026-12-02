"""Corpus-wide batched embeddings through the OpenAI-compatible embedding service.

Replaces the per-insert embedding calls of the structural build with one global pass:
all chunk texts of the corpus are planned first, embedded in large concurrent batches,
and served from memory while LightRAG inserts the documents. Graph (entity/relation)
vectors are the token-weighted mean of their source chunk vectors, the method used for
the submitted index. Any text that was not precomputed is embedded on demand.
"""
import asyncio
import json
import os
import time
from pathlib import Path

import httpx
import numpy as np


class HTTPBatchEncoder:
    def __init__(self, base_url, model, api_key, *, batch_size=64, char_budget=120_000, concurrency=8,
                 timeout=600.0, retries=4, dim=1024):
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model, self.api_key, self.dim = model, api_key or "EMPTY", dim
        self.batch_size, self.char_budget, self.concurrency = batch_size, char_budget, concurrency
        self.timeout, self.retries = timeout, retries
        self.precomputed = None
        self.client = None
        self.stats = dict(requests=0, texts=0, characters=0, retries=0, seconds=0.0,
                          served_precomputed=0, on_demand_texts=0)

    def _client(self):
        if self.client is None:
            limits = httpx.Limits(max_connections=self.concurrency, max_keepalive_connections=self.concurrency)
            self.client = httpx.AsyncClient(timeout=self.timeout, limits=limits)
        return self.client

    def _batches(self, texts):
        batch, chars = [], 0
        for index, text in enumerate(texts):
            if batch and (len(batch) >= self.batch_size or chars + len(text) > self.char_budget):
                yield batch
                batch, chars = [], 0
            batch.append(index)
            chars += len(text)
        if batch:
            yield batch

    async def _request(self, texts):
        payload = {"model": self.model, "input": texts}
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
        delay = 1.0
        for attempt in range(self.retries + 1):
            try:
                response = await self._client().post(self.url, json=payload, headers=headers)
                if response.status_code >= 500 or response.status_code == 429:
                    raise httpx.HTTPStatusError("retryable", request=response.request, response=response)
                response.raise_for_status()
                data = sorted(response.json()["data"], key=lambda row: row["index"])
                if len(data) != len(texts):
                    raise RuntimeError("Embedding service returned a different number of vectors")
                return np.asarray([row["embedding"] for row in data], dtype=np.float32)
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == self.retries:
                    raise
                self.stats["retries"] += 1
                await asyncio.sleep(delay)
                delay = min(delay * 2, 15.0)

    async def encode(self, texts):
        texts = list(texts)
        result = np.empty((len(texts), self.dim), dtype=np.float32)
        if not texts:
            return result
        started = time.perf_counter()
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run(indices):
            async with semaphore:
                vectors = await self._request([texts[i] for i in indices])
            if vectors.shape != (len(indices), self.dim) or not np.isfinite(vectors).all():
                raise RuntimeError("Invalid embedding vectors from the embedding service")
            result[indices] = vectors

        batches = list(self._batches(texts))
        await asyncio.gather(*(run(indices) for indices in batches))
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        if (norms < 1e-12).any():
            raise RuntimeError("Zero embedding vector returned")
        result /= norms
        self.stats["requests"] += len(batches)
        self.stats["texts"] += len(texts)
        self.stats["characters"] += sum(map(len, texts))
        self.stats["seconds"] += time.perf_counter() - started
        return result

    async def __call__(self, texts, **kwargs):
        if isinstance(texts, (str, bytes)):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        if self.precomputed is None:
            return await self.encode(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self.precomputed]
        if missing:
            self.stats["on_demand_texts"] += len(missing)
            for text, vector in zip(missing, await self.encode(missing)):
                self.precomputed[text] = vector
        self.stats["served_precomputed"] += len(texts) - len(missing)
        return np.stack([self.precomputed[t] for t in texts])

    def snapshot(self):
        return dict(self.stats, url=self.url, model=self.model, batch_size=self.batch_size,
                    concurrency=self.concurrency)

    async def aclose(self):
        self.precomputed = None
        if self.client is not None:
            await self.client.aclose()
            self.client = None


_ACTIVE = None


def install(module):
    """Use the embedding service for the build and precompute the whole corpus once."""
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError("Encoder already installed")
    _ACTIVE = HTTPBatchEncoder(
        module.LLM_EMBED_BASE_URL, module.LLM_EMBED_MODEL,
        os.getenv("EMBEDDING_MODEL_API_KEY") or os.getenv("EMBEDDING_BINDING_API_KEY") or "EMPTY",
        batch_size=int(os.getenv("BUILD_EMBED_BATCH_SIZE", "64")),
        char_budget=int(os.getenv("BUILD_EMBED_CHAR_BUDGET", "120000")),
        concurrency=int(os.getenv("BUILD_EMBED_CONCURRENCY", "8")),
        dim=int(os.getenv("EMBEDDING_DIM", "1024")),
    )
    encoder = _ACTIVE
    module.vllm_embedding_async = encoder
    derive_graph = os.getenv("BUILD_DERIVE_GRAPH_VECTORS", "1") == "1"
    original = module.VLLMRAGIntegration

    class GloballyBatched(original):
        async def initialize_rag(self):
            ready = await super().initialize_rag()
            if not ready:
                return ready
            import structural_graph
            original_plan = structural_graph.plan_document
            processed = self._build_processed_file_set()
            plans, unique = {}, {}
            started = time.perf_counter()
            for source in sorted(Path(module.doc_file_path).rglob("*_content_list.json")):
                file_path = source.stem.replace("_content_list", "") + ".pdf"
                if file_path in processed:
                    continue
                if file_path in plans:
                    raise RuntimeError("Duplicate source filename: " + file_path)
                items = json.loads(source.read_text(encoding="utf-8"))
                plan = original_plan(items, file_path, self.rag.lightrag.tokenizer)
                plans[file_path] = plan
                texts = [row["content"] for row in plan["chunks"].values()]
                if not derive_graph:
                    texts.extend(name + "\n" + row["description"] for name, row in plan["nodes"].items())
                    texts.extend(row["keywords"] + "\t" + row["src_id"] + "\n" + row["tgt_id"] + "\n" + row["description"]
                                 for row in plan["edges"])
                for text in texts:
                    unique.setdefault(text, len(unique))
            plan_seconds = time.perf_counter() - started
            values = await encoder.encode(list(unique))
            encoder.precomputed = {text: values[index] for text, index in unique.items()}
            derived = 0
            if derive_graph and plans:
                from lightrag.constants import GRAPH_FIELD_SEP
                vectors = {cid: encoder.precomputed[row["content"]]
                           for plan in plans.values() for cid, row in plan["chunks"].items()}
                weights = {cid: max(1, row["tokens"])
                           for plan in plans.values() for cid, row in plan["chunks"].items()}

                def source_mean(source_ids):
                    ids = [cid for cid in source_ids.split(GRAPH_FIELD_SEP) if cid in vectors]
                    if not ids:
                        return None
                    mean = np.average(np.stack([vectors[cid] for cid in ids]), axis=0,
                                      weights=np.array([weights[cid] for cid in ids], dtype=np.float32))
                    norm = np.linalg.norm(mean)
                    return (mean / norm).astype(np.float32) if np.isfinite(norm) and norm > 1e-12 else None

                for plan in plans.values():
                    for name, row in plan["nodes"].items():
                        vector = source_mean(row["source_id"])
                        if vector is not None:
                            encoder.precomputed.setdefault(name + "\n" + row["description"], vector)
                            derived += 1
                    for row in plan["edges"]:
                        vector = source_mean(row["source_id"])
                        if vector is not None:
                            content = row["keywords"] + "\t" + row["src_id"] + "\n" + row["tgt_id"] + "\n" + row["description"]
                            encoder.precomputed.setdefault(content, vector)
                            derived += 1
                marker = Path(self.rag.config.working_dir) / "structural_graph.json"
                if marker.is_file():
                    profile = json.loads(marker.read_text())
                    profile.update(graph_vector_method="token_weighted_source_chunk_mean_v1")
                    marker.write_text(json.dumps(profile, indent=2) + "\n")
                    self.structural_profile = profile
            encoder.stats.update(global_documents=len(plans), global_unique_texts=len(unique),
                                 derived_graph_vectors=derived, plan_seconds=round(plan_seconds, 2))
            print(f"Global embedding: {len(plans)} documents, {len(unique)} texts, "
                  f"{derived} derived graph vectors, {encoder.stats['seconds']:.1f}s", flush=True)

            def reuse_plan(items, file_path, tokenizer):
                plan = plans.get(file_path)
                if plan is None or items != plan["source_items"]:
                    return original_plan(items, file_path, tokenizer)
                return plan

            structural_graph.plan_document = reuse_plan
            return ready

    module.VLLMRAGIntegration = GloballyBatched
    return encoder
