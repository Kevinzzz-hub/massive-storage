"""Experimental grouped text graph extraction; original retrieval chunks stay intact."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
import inspect
import math
from types import MethodType

from lightrag.operate import extract_entities
from lightrag.prompt import PROMPTS

PINNED_VERSION = "1.4.9.11"


def plan_groups(chunks, tokenizer, max_chunks=4, max_tokens=1200):
    if isinstance(max_chunks, bool) or not 2 <= max_chunks <= 8:
        raise ValueError("max_chunks must be 2..8")
    if isinstance(max_tokens, bool) or not 300 <= max_tokens <= 4096:
        raise ValueError("max_tokens must be 300..4096")
    ordered = []
    for key, row in chunks.items():
        if not isinstance(key, str) or not key or not isinstance(row, dict):
            raise ValueError("Invalid chunk identity")
        if not row.get("full_doc_id") or not row.get("file_path") or not isinstance(row.get("content"), str):
            raise ValueError("Grouping requires explicit document, path and content")
        if not isinstance(row.get("chunk_order_index"), int):
            raise ValueError("Grouping requires chunk_order_index")
        ordered.append((key, row))
    ordered.sort(key=lambda p: (p[1]["full_doc_id"], p[1]["file_path"], p[1]["chunk_order_index"], p[0]))
    groups, current = [], []
    for item in ordered:
        row = item[1]
        compatible = not current or (
            row["full_doc_id"] == current[0][1]["full_doc_id"] and
            row["file_path"] == current[0][1]["file_path"] and
            row["chunk_order_index"] == current[-1][1]["chunk_order_index"] + 1 and
            not row.get("is_multimodal") and not current[-1][1].get("is_multimodal")
        )
        joined = "\n\n".join(p[1]["content"] for p in current + [item])
        if current and (not compatible or len(current) >= max_chunks or len(tokenizer.encode(joined)) > max_tokens):
            groups.append(current)
            current = []
        current.append(item)
    if current:
        groups.append(current)
    return groups


def expand_provenance(results, members):
    """Conservative group-level support. Not per-fact localization or byte equivalence."""
    ids = [key for key, _ in members]
    result = []
    for nodes, edges in results:
        new_nodes, new_edges = defaultdict(list), defaultdict(list)
        for entity, records in nodes.items():
            for record in records:
                for chunk_id in ids:
                    row = deepcopy(record)
                    row["source_id"] = chunk_id
                    new_nodes[entity].append(row)
        for edge, records in edges.items():
            for record in records:
                weight = float(record.get("weight", 1.0))
                if not math.isfinite(weight):
                    raise ValueError("Invalid relationship weight")
                for chunk_id in ids:
                    row = deepcopy(record)
                    row["source_id"] = chunk_id
                    row["weight"] = weight / len(ids)
                    new_edges[edge].append(row)
        result.append((new_nodes, new_edges))
    return result



def validate_completion(output):
    if not isinstance(output, str) or PROMPTS["DEFAULT_COMPLETION_DELIMITER"] not in output:
        raise ValueError("Grouped extraction incomplete; original chunks required")
    delimiter = PROMPTS["DEFAULT_TUPLE_DELIMITER"]
    for line in output.splitlines():
        fields = line.strip().split(delimiter)
        kind = fields[0].strip().strip('"()').lower()
        expected = {"entity": 4, "relation": 5}.get(kind)
        if expected is not None and len(fields) != expected:
            raise ValueError("Grouped extraction malformed record; original chunks required")

def enable_grouped_extraction(rag, *, max_chunks=4, max_tokens=1200, fallback=True):
    if version("lightrag-hku") != PINNED_VERSION:
        raise RuntimeError("Grouped extraction requires pinned LightRAG")
    expected = ("self", "chunk", "pipeline_status", "pipeline_status_lock")
    if tuple(inspect.signature(type(rag)._process_extract_entities).parameters) != expected:
        raise RuntimeError("LightRAG extraction interface changed")
    original = rag._process_extract_entities
    if getattr(rag, "_grouped_graph_enabled", False):
        raise RuntimeError("Grouped extraction already installed")
    stats = dict(input_chunks=0, extraction_units=0, grouped_units=0,
                 fallback_groups=0, fallback_chunks=0, successful_groups=0)
    profile = dict(schema=1, mode="grouped_text_graph", max_chunks=max_chunks,
                   max_tokens=max_tokens, fallback=fallback, lightrag_version=PINNED_VERSION,
                   provenance="conservative_group_to_original_chunks",
                   node_type_votes="one vote per source chunk; group size can affect type votes",
                   relation_weights="group edge weight distributed across source rows",
                   retrieval_chunking_unchanged=True, byte_equivalence_claim=False)

    async def grouped(self, chunk, pipeline_status=None, pipeline_status_lock=None):
        if not chunk:
            return []
        groups = plan_groups(chunk, self.tokenizer, max_chunks, max_tokens)
        stats["input_chunks"] += len(chunk)
        stats["extraction_units"] += len(groups)

        async def run_group(members):
            if len(members) == 1:
                return await original(dict(members), pipeline_status, pipeline_status_lock)
            stats["grouped_units"] += 1
            content = "\n\n".join(row["content"] for _, row in members)
            # Cache refers to an existing representative chunk; stored retrieval
            # content is never replaced by the extraction-only joined content.
            group_id = members[0][0]
            record = dict(members[0][1], content=content, tokens=len(self.tokenizer.encode(content)))
            config = (self._build_global_config() if hasattr(self, "_build_global_config") else asdict(self))
            config = dict(config)
            model = config["llm_model_func"]

            async def complete(*args, **kwargs):
                output = await model(*args, **kwargs)
                validate_completion(output)
                return output

            config["llm_model_func"] = complete
            try:
                parsed = await extract_entities(
                    {group_id: record}, global_config=config,
                    pipeline_status=pipeline_status, pipeline_status_lock=pipeline_status_lock,
                    llm_response_cache=self.llm_response_cache, text_chunks_storage=self.text_chunks)
                expanded = expand_provenance(parsed, members)
                stats["successful_groups"] += 1
                return expanded
            except Exception as exc:
                if not fallback or type(exc).__name__ == "PipelineCancelledException":
                    raise
                stats["fallback_groups"] += 1
                stats["fallback_chunks"] += len(members)
                return await original(dict(members), pipeline_status, pipeline_status_lock)

        tasks = [asyncio.create_task(run_group(group)) for group in groups]
        try:
            outputs = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return [row for rows in outputs for row in rows]

    # Validate configuration even before the first document is processed.
    plan_groups({}, rag.tokenizer, max_chunks, max_tokens)
    rag._process_extract_entities = MethodType(grouped, rag)
    rag._grouped_graph_enabled = True
    return profile, stats
