"""Read-only source-index interface probe: local embedding, never answer generation.

A byte-identical disposable storage copy protects the completed benchmark index
from library initialization, marker writes, and query cache updates. This is an
interface/evidence compatibility check, not an answer-accuracy benchmark.
"""
import argparse
import asyncio
import base64
from collections import Counter
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(os.environ.get("BENCHMARK_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
LAB = Path(__file__).resolve().parent
SOURCE = LAB / "candidate_source/baseline"
REPRESENTATIVES = ("energy_2497225", "healthcare_7083619",
                   "commerce_manufacturing_0501317")
IMAGE_PATTERN = re.compile(
    r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def inventory(storage):
    return {str(p.relative_to(storage)): sha(p)
            for p in sorted(storage.rglob("*")) if p.is_file()}


def label(value):
    return " ".join(map(str, value)) if isinstance(value, list) else str(value or "")


def select_probe(manifest, name):
    entry = next(row for row in manifest if row["name"] == name)
    prepared = Path(entry["prepared"])
    if sha(prepared) != entry["prepared_sha256"]:
        raise RuntimeError("Prepared source input changed")
    items = json.loads(prepared.read_text(encoding="utf-8"))
    title = next((label(i.get("text")).strip() for i in items
                  if i.get("type") == "text" and i.get("text_level")), name)
    candidates = [i for i in items if i.get("type") != "text"
                  and (i.get("img_path") or i.get("image_path"))]
    if not candidates:
        raise RuntimeError("Representative has no original image asset")
    target = next((i for i in candidates
                   if label(i.get(i["type"] + "_caption")).strip()), candidates[0])
    caption = label(target.get(target["type"] + "_caption")).strip()
    if not caption and target["type"] == "table":
        caption = re.sub(r"<[^>]+>", " ", str(target.get("table_body", "")))
        caption = " ".join(caption.split())[:180]
    caption = caption or "source illustration"
    # Keywords are supplied explicitly to avoid automatic LLM keyword extraction.
    query = f"Locate source evidence in {title[:220]}. {caption[:180]}"
    return dict(file_ref=name + ".pdf", query=query, title=title, caption=caption,
                hl_keywords=["source document page contains", caption[:120]],
                ll_keywords=[title[:220], caption[:180], name + ".pdf"],
                expected_image_path=target.get("img_path") or target.get("image_path"))


async def probe(args):
    for value in (args.benchmark, args.name):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
            raise ValueError("Use simple benchmark/probe names")
    benchmark = LAB / "benchmarks" / args.benchmark
    result = json.loads((benchmark / "result.json").read_text(encoding="utf-8"))
    if not result.get("success") or result.get("arm") != "structural":
        raise RuntimeError("Require a successfully completed structural benchmark")
    if result["counts"]["processed"] != args.expect_documents:
        raise RuntimeError("Unexpected source document count; build may be incomplete")
    source_code = json.loads((benchmark / "source_manifest.json").read_text())
    for relative in ("raganything/query.py", "rag-anything-experiments/rag_scripts/structural_graph.py"):
        if source_code.get(relative) != sha(SOURCE / relative):
            raise RuntimeError("Candidate code differs from completed structural build")
    source_storage = benchmark / "storage"
    marker = json.loads((source_storage / "structural_graph.json").read_text())
    if marker.get("schema") != 1 or marker.get("mode") != "structural_graph":
        raise RuntimeError("Unexpected structural index marker")
    out = LAB / "probes" / args.name
    if out.exists():
        raise RuntimeError("Probe output already exists; refuse reuse")
    out.mkdir(parents=True)
    before = inventory(source_storage)
    save(out / "source_storage_before.json", before)
    storage = out / "storage_copy"
    shutil.copytree(source_storage, storage)
    if inventory(storage) != before:
        raise RuntimeError("Disposable storage copy differs from source")
    (out / "logs").mkdir()
    manifest = result["input_manifest"]
    probes = [select_probe(manifest, name) for name in REPRESENTATIVES]
    original_assets = {}
    for row in manifest:
        for item in row.get("images", []):
            path = str(Path(item["path"]).resolve())
            original_assets[path] = item["sha256"]
    # The copied index may receive query-cache/initialization writes; the source
    # index must retain exactly the same files and bytes before and after.
    config = out / "probe.env"
    profile = (benchmark / "build.env").read_text(encoding="utf-8")
    parsed_root = Path(manifest[0]["prepared"]).parent.parent
    profile += "\n" + "\n".join([
        "RAG_STORAGE=" + str(storage), "DOC_FILE_PATH=" + str(parsed_root),
        "PARSER_OUTPUT_DIR=" + str(parsed_root), "LOG_DIR=" + str(out / "logs"),
        "QUERY_CLOUD_GENERATION=false", "BUILD_STRUCTURAL_GRAPH=1",
        "BUILD_GROUPED_GRAPH_EXTRACTION=0", "LIGHT_BUILD_CHUNKS_ONLY=0",
        "BUILD_COMPACT_GRAPH_DESCRIPTIONS=0", "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1", "RERANK_BY_DEFAULT=false", ""
    ])
    config.write_text(profile, encoding="utf-8")
    os.environ["DOTENV_FILE"] = str(config)
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(SOURCE / "rag-anything-experiments/rag_scripts"))
    helper = load(LAB / "benchmark_build.py", "probe_build_helpers")
    bridge = None
    bridge_log = None
    integration = None
    generations, transports, vector_searches, rows = [], [], [], []
    report = dict(success=False, purpose="interface_and_original_evidence_probe",
                  answer_accuracy_measured=False, source_index=str(source_storage),
                  disposable_index=str(storage), source_root=str(SOURCE),
                  generation_attempts=0, paid_provider_calls=0, results=rows,
                  candidate_code_sha256={relative: sha(SOURCE / relative)
                    for relative in ("raganything/query.py",
                      "rag-anything-experiments/rag_scripts/structural_graph.py")})
    try:
        try:
            helper.request("/api/tags")
        except Exception:
            bridge_log = (out / "bridge.log").open("w")
            bridge = subprocess.Popen(
                [str(ROOT / ".venv/bin/python"),
                 str(SOURCE / "local_services/ollama_bridge.py"),
                 "--host", "127.0.0.1", "--port", "11435"],
                cwd=SOURCE, stdout=bridge_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 30
            while True:
                try:
                    helper.request("/api/tags")
                    break
                except Exception:
                    if bridge.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Local embedding bridge unavailable")
                    await asyncio.sleep(.5)
        # No model unload/reload or generation control requests are issued.
        import httpx
        original_async_send = httpx.AsyncClient.send
        original_sync_send = httpx.Client.send

        def validate_request(req):
            if (req.method != "POST" or req.url.scheme != "http"
                    or req.url.host != "127.0.0.1" or req.url.port != 11435
                    or req.url.path != "/v1/embeddings"):
                generations.append(dict(layer="http_guard", path=req.url.path))
                raise AssertionError("Probe permits only loopback embedding requests")
            payload = json.loads(req.content or b"{}")
            if payload.get("model") != "bge-m3:latest":
                raise AssertionError("Unexpected embedding model")

        async def guarded_send(client, req, *a, **kw):
            await req.aread()
            validate_request(req)
            started = time.perf_counter()
            response = await original_async_send(client, req, *a, **kw)
            transports.append(dict(path=req.url.path, model="bge-m3:latest",
                                   status=response.status_code,
                                   seconds=time.perf_counter() - started))
            return response

        def guarded_sync_send(client, req, *a, **kw):
            validate_request(req)
            response = original_sync_send(client, req, *a, **kw)
            transports.append(dict(path=req.url.path, model="bge-m3:latest",
                                   status=response.status_code))
            return response

        httpx.AsyncClient.send = guarded_send
        httpx.Client.send = guarded_sync_send

        async def forbidden_generation(*_a, **_kw):
            generations.append(dict(layer="llm_vlm_stub"))
            raise AssertionError("Generation is forbidden in retrieval probe")

        builder = load(SOURCE / "rag-anything-experiments/rag_scripts/rag_build_index_vllm.py",
                       "structural_probe_builder")
        builder.llm_model_func = forbidden_generation
        builder.vision_model_func = forbidden_generation
        import raganything
        import raganything.processor
        import raganything.query
        for module in (raganything, raganything.processor, raganything.query):
            if not Path(module.__file__).resolve().is_relative_to(SOURCE.resolve()):
                raise RuntimeError("Runtime imported an unexpected editable source")
        report["runtime_sources"] = {
            m.__name__: str(Path(m.__file__).resolve())
            for m in (raganything, raganything.processor, raganything.query)}
        integration = builder.VLLMRAGIntegration()
        if not await integration.initialize_rag():
            raise RuntimeError("Existing structural index initialization failed")
        rag = integration.rag
        lr = rag.lightrag
        rag.llm_model_func = forbidden_generation
        rag.vision_model_func = forbidden_generation
        lr.llm_model_func = forbidden_generation
        lr.rerank_model_func = None
        from lightrag import QueryParam
        from raganything.query import QueryMixin
        # Track actual vector searches separately from the final merged chunks.
        for kind, vdb in (("chunks", lr.chunks_vdb), ("entities", lr.entities_vdb),
                          ("relationships", lr.relationships_vdb)):
            original_query = vdb.query

            async def tracked_query(*a, _fn=original_query, _kind=kind, **kw):
                found = await _fn(*a, **kw)
                vector_searches.append(dict(kind=_kind, count=len(found)))
                return found
            vdb.query = tracked_query
        for number, item in enumerate(probes, 1):
            start_search = len(vector_searches)
            data = await lr.aquery_data(item["query"], QueryParam(
                mode="mix", hl_keywords=item["hl_keywords"], ll_keywords=item["ll_keywords"],
                enable_rerank=False, top_k=24, chunk_top_k=24,
                max_total_tokens=18000, max_entity_tokens=5000, max_relation_tokens=4000,
                model_func=forbidden_generation))
            save(out / f"query_{number}_data.json", data)
            body = data.get("data", {})
            chunks = body.get("chunks", [])
            entities = body.get("entities", [])
            relations = body.get("relationships", [])
            searches = vector_searches[start_search:]
            if data.get("status") != "success" or not chunks:
                raise RuntimeError("Actual aquery_data returned no document chunks")
            if not entities and not relations:
                raise RuntimeError("Actual aquery_data returned no graph data")
            if not any(r["kind"] == "chunks" and r["count"] > 0 for r in searches):
                raise RuntimeError("No actual chunk vector-search results")
            source_paths = sorted({r.get("file_path", "") for r in chunks})
            if item["file_ref"] not in source_paths:
                raise RuntimeError("Representative source absent from final chunks")
            prompt = "\n\n".join(r.get("content", "") for r in chunks)
            # Use the actual, unchanged query mixin; construct messages only.
            query = QueryMixin()
            query.logger = logging.getLogger("structural_probe")
            query.config = rag.config
            enhanced, count = await query._process_image_paths_for_vlm(prompt, max_images=8)
            messages = query._build_vlm_messages_with_images(enhanced, item["query"], "")
            payloads = [
                part["image_url"]["url"]
                for message in messages if isinstance(message.get("content"), list)
                for part in message["content"] if part.get("type") == "image_url"]
            payload_hashes = [hashlib.sha256(base64.b64decode(url.split(",", 1)[1])).hexdigest()
                              for url in payloads]
            image_records = []
            for raw_path in dict.fromkeys(IMAGE_PATTERN.findall(prompt)):
                image = Path(raw_path.strip()).resolve()
                if not image.is_file():
                    raise RuntimeError("Retrieved original image path is unavailable")
                original_sha = original_assets.get(str(image))
                if original_sha is None or sha(image) != original_sha:
                    raise RuntimeError("Retrieved image is not a verified original asset")
                image_records.append(dict(path=str(image), original_sha256=original_sha,
                                          present_in_message_payload=original_sha in payload_hashes))
            if not image_records or not payloads:
                raise RuntimeError("Retrieved sources supplied no original image payload")
            expected_image = str(Path(item["expected_image_path"]).resolve())
            expected_image_sha = original_assets[expected_image]
            if expected_image_sha not in payload_hashes:
                raise RuntimeError("Representative source image absent from actual message payloads")
            if len(payloads) != count:
                raise RuntimeError("Image marker/message payload count differs")
            if any(value not in original_assets.values() for value in payload_hashes):
                raise RuntimeError("Message payload differs from verified original images")
            rows.append(dict(query_number=number, representative=item,
                             source_paths=source_paths, chunks=len(chunks),
                             graph_entities=len(entities), graph_relationships=len(relations),
                             vector_searches=searches, retrieved_images=image_records,
                             representative_image_in_payload=True,
                             expected_image_sha256=expected_image_sha,
                             image_payloads=len(payloads), payload_sha256=payload_hashes,
                             compatibility_only=True))
        if generations:
            raise RuntimeError("A forbidden generation path was attempted")
        report["success"] = True
    except BaseException as exc:
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        raise
    finally:
        if integration is not None and integration.rag is not None:
            await integration.rag.finalize_storages()
        if bridge is not None:
            bridge.terminate()
            try:
                bridge.wait(timeout=15)
            except subprocess.TimeoutExpired:
                bridge.kill()
                bridge.wait()
        if bridge_log:
            bridge_log.close()
        after = inventory(source_storage)
        report.update(source_storage_unchanged=before == after,
                      generation_attempts=len(generations),
                      generation_attempt_details=generations,
                      actual_embedding_requests=transports,
                      embedding_request_count=len(transports),
                      limitations=[
                          "Uses a byte-identical disposable index copy to preserve source bytes.",
                          "Keywords supplied explicitly; no answer generation or accuracy measured.",
                          "Queries use source titles/captions for generic interface checks.",
                          "No reranking, model unloading or source-index insertion is performed."])
        if before != after or generations:
            report["success"] = False
        save(out / "source_storage_after.json", after)
        save(out / "result.json", report)
    if not report["success"]:
        raise RuntimeError("Retrieval probe did not satisfy all compatibility checks")
    print("RETRIEVAL_PROBE_PASS", len(rows), "queries", len(transports), "embedding requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="structural_corpus100_cold2")
    parser.add_argument("--name", default="structural_corpus100_probe1")
    parser.add_argument("--expect-documents", type=int, default=100)
    asyncio.run(probe(parser.parse_args()))
