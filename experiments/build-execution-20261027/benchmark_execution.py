"""Fresh local-only paired build benchmark. No query or paid provider calls."""
import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(os.environ["BENCHMARK_PROJECT_ROOT"])
LAB = Path(__file__).resolve().parent
FROZEN = LAB / "frozen"
MASTER = Path(os.environ["BENCHMARK_PARSED_ROOT"])
MODELS = ("qwen3.5-rag:latest", "bge-m3:latest")
PHASE = "initialization"
DOCUMENT = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(names):
    label = "+".join(sorted(names))
    if len(label) > 150:
        label = "corpus_" + str(len(names)) + "_" + hashlib.sha256(label.encode()).hexdigest()[:12]
    selected = FROZEN / "inputs" / label
    rows = []
    for name in names:
        source = MASTER / name / "auto" / (name + "_content_list.json")
        original = json.loads(source.read_text())
        items, images = copy.deepcopy(original), []
        for item in items:
            for key in ("img_path", "image_path"):
                if not item.get(key):
                    continue
                raw = item[key]
                image = Path(raw.replace("\\", "/"))
                candidates = [image] if image.is_absolute() else [source.parent / image, MASTER.parent / image, MASTER / image]
                actual = next((p.resolve() for p in candidates if p.is_file()), None)
                if actual is None:
                    raise FileNotFoundError("Missing original image")
                item[key] = str(actual)
                images.append(dict(original_reference=raw, path=str(actual), sha256=sha(actual)))
        target = selected / name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
        if target.exists() and target.read_bytes() != data:
            raise RuntimeError("Prepared input changed between benchmark arms")
        if not target.exists():
            target.write_bytes(data)
        rows.append(dict(name=name, original=str(source), original_sha256=sha(source),
                         prepared=str(target), prepared_sha256=sha(target),
                         items=len(items), types=dict(Counter(i["type"] for i in items)), images=images))
    return selected, rows


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request("http://127.0.0.1:11435" + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


async def benchmark(args):
    global PHASE, DOCUMENT
    runner_started = time.perf_counter()
    source = LAB / ("reference_source" if args.arm == "reference" else "execution_source") / "baseline"
    out = LAB / "benchmarks" / args.name
    if out.exists():
        raise RuntimeError("Benchmark name already exists; refuse reuse")
    out.mkdir(parents=True)
    (out / "logs").mkdir()
    bridge = None
    bridge_log = None
    instances = []
    transport_records = []
    flush_records = []
    module = None
    metrics = None
    failure = None
    try:
        try:
            request("/api/tags")
        except Exception:
            bridge_log = (out / "bridge.log").open("w")
            bridge = subprocess.Popen(
                [str(ROOT / ".venv/bin/python"), str(source / "local_services/ollama_bridge.py"),
                 "--host", "127.0.0.1", "--port", "11435"],
                cwd=source, stdout=bridge_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 30
            while True:
                try:
                    request("/api/tags")
                    break
                except Exception:
                    if bridge.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("Local model bridge unavailable")
                    await asyncio.sleep(.5)
        tags = request("/api/tags")
        available = {row["name"]: row for row in tags["models"]}
        if not set(MODELS) <= set(available):
            raise RuntimeError("Required original local models unavailable")
        expected_models = json.loads((FROZEN / "benchmarks/structural_corpus100_cold2/result.json").read_text())["models"]
        if any(available[name]["digest"] != expected_models[name] for name in MODELS):
            raise RuntimeError("Local model weights differ from the frozen measured candidate")
        initially_loaded = request("/api/ps").get("models", [])
        unexpected = [m["name"] for m in initially_loaded if m["name"] not in MODELS]
        if unexpected:
            raise RuntimeError("Other local models loaded; do not interrupt another workload")
        for row in initially_loaded:
            request("/api/generate", dict(model=row["name"], keep_alive=0, stream=False))
        reset_deadline = time.monotonic() + 30
        while request("/api/ps").get("models"):
            if time.monotonic() > reset_deadline:
                raise RuntimeError("Could not reset original models for matched cold start")
            await asyncio.sleep(.5)
        inputs, manifest = prepare(args.documents)
        save(out / "input_manifest.json", manifest)
        config = out / "build.env"
        profile = (FROZEN / "baseline_source/baseline/baseline.cloud-optimized.env").read_text()
        profile += "\n" + "\n".join([
            "RAG_STORAGE=" + str(out / "storage"), "DOC_FILE_PATH=" + str(inputs),
            "PARSER_OUTPUT_DIR=" + str(inputs), "LOG_DIR=" + str(out / "logs"),
            "BENCHMARK_NAME=" + str(out / "bench"), "QUERY_CLOUD_GENERATION=false",
            "BUILD_RAW_EVIDENCE_ONLY=0", "BUILD_RAW_BULK_INSERT=0",
            "LIGHT_BUILD_CHUNKS_ONLY=0", "BUILD_COMPACT_GRAPH_DESCRIPTIONS=0",
            "BUILD_GROUPED_GRAPH_EXTRACTION=0",
            "BUILD_STRUCTURAL_GRAPH=1",
            "BUILD_GRAPH_GROUP_MAX_CHUNKS=4", "BUILD_GRAPH_GROUP_MAX_TOKENS=1200",
            "LLM_BINDING_HOST=http://127.0.0.1:11435/v1",
            "VLLM_BINDING_HOST=http://127.0.0.1:11435/v1",
            "EMBEDDING_BINDING_HOST=http://127.0.0.1:11435/v1",
            "LLM_MODEL=qwen3.5-rag:latest", "VLLM_MODEL=qwen3.5-rag:latest",
            "EMBEDDING_MODEL=bge-m3:latest", "LLM_MODEL_API_KEY=ollama",
            "VLLM_MODEL_API_KEY=ollama", "EMBEDDING_MODEL_API_KEY=ollama",
            "BUILD_LLM_MAX_ASYNC=1", "BUILD_EMBEDDING_BATCH_NUM=10",
            "MAX_CONCURRENT_FILES=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", ""
        ])
        config.write_text(profile)
        os.environ["DOTENV_FILE"] = str(config)
        os.chdir(source)
        sys.path.insert(0, str(source))
        sys.path.insert(0, str(source / "rag-anything-experiments/rag_scripts"))
        observer = load(FROZEN / "candidate_source/baseline/raganything/build_metrics.py", "bench_metrics")
        metrics = observer.BuildMetrics(out / "logical_calls.jsonl")
        import httpx
        original_send = httpx.AsyncClient.send

        async def observed_send(client, req, *a, **kw):
            if req.url.scheme != "http" or req.url.host not in ("127.0.0.1", "localhost"):
                raise RuntimeError("Build benchmark blocks non-loopback HTTP providers")
            payload = json.loads((await req.aread()) or b"{}")
            if not req.url.path.endswith("/embeddings"):
                raise AssertionError("Structural build attempted model generation")
            start = time.perf_counter()
            event = dict(path=req.url.path, model=payload.get("model"),
                         phase_at_start=PHASE, document_at_start=DOCUMENT,
                         start_seconds=start-runner_started,
                         request_sha256=hashlib.sha256(req.content).hexdigest())
            if req.url.path.endswith("/embeddings"):
                event["kind"] = "embedding"
                event["input_texts"] = len(payload.get("input", [])) if isinstance(payload.get("input"), list) else 1
            else:
                event["kind"] = "vlm" if any(
                    isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
                    for m in payload.get("messages", [])) else "llm"
            try:
                response = await original_send(client, req, *a, **kw)
                await response.aread()
                event["http_status"] = response.status_code
                try:
                    usage = response.json().get("usage")
                    if isinstance(usage, dict):
                        event["usage"] = {k: v for k, v in usage.items() if isinstance(v, int)}
                except ValueError:
                    pass
                return response
            except BaseException as exc:
                event["error_type"] = type(exc).__name__
                raise
            finally:
                event["duration_seconds"] = time.perf_counter()-start
                transport_records.append(event)
                with (out / "provider_calls.jsonl").open("a") as stream:
                    stream.write(json.dumps(event) + "\n")
                print("PROVIDER", event["kind"], event["phase_at_start"],
                      round(event["duration_seconds"], 2), event.get("usage", {}), flush=True)

        httpx.AsyncClient.send = observed_send
        build_started = time.perf_counter()
        module = load(source / "rag-anything-experiments/rag_scripts/rag_build_index_vllm.py", "paired_build")
        import raganything
        import raganything.processor
        assert Path(raganything.__file__).resolve().is_relative_to(source)
        assert Path(raganything.processor.__file__).resolve().is_relative_to(source)
        for function, kind in (("llm_model_func", "llm"), ("vision_model_func", "vlm"), ("vllm_embedding_async", "embedding")):
            setattr(module, function, metrics.wrap_async(getattr(module, function), kind=kind))
        from raganything.telemetry import StageTelemetry
        old_stage = StageTelemetry.stage

        @contextmanager
        def stage(instance, name, **fields):
            global PHASE
            previous, PHASE = PHASE, name
            try:
                with metrics.scope(stage=name), old_stage(instance, name, **fields):
                    yield
            finally:
                PHASE = previous

        StageTelemetry.stage = stage
        original_class = module.VLLMRAGIntegration

        class Observed(original_class):
            def __init__(self):
                super().__init__()
                instances.append(self)

            async def initialize_rag(self):
                ready = await super().initialize_rag()
                self.execution_controller = None
                if ready and self.rag:
                    lr = self.rag.lightrag
                    fields = ("full_docs", "text_chunks", "entities_vdb", "relationships_vdb",
                              "chunks_vdb", "chunk_entity_relation_graph", "full_entities",
                              "full_relations", "entity_chunks", "relation_chunks", "doc_status",
                              "llm_response_cache")
                    for field in fields:
                        storage = getattr(lr, field, None)
                        if storage is None:
                            continue
                        original_callback = storage.index_done_callback
                        async def measured_callback(*a, _fn=original_callback, _field=field, **kw):
                            started = time.perf_counter()
                            event = dict(storage=_field, document=DOCUMENT, phase=PHASE)
                            try:
                                value = await _fn(*a, **kw)
                                event["returned_false"] = value is False
                                return value
                            except BaseException as exc:
                                event["error_type"] = type(exc).__name__
                                raise
                            finally:
                                event["seconds"] = time.perf_counter() - started
                                flush_records.append(event)
                        storage.index_done_callback = measured_callback
                    if args.arm == "execution":
                        execution = load(LAB / "structural_execution.py", "execution_adapter")
                        self.execution_controller = execution.enable_deferred_checkpoints(
                            self.rag, checkpoint_documents=args.checkpoint_documents)
                    original_insert = self.rag.insert_content_list
                    async def scoped_insert(*a, **kw):
                        global DOCUMENT
                        previous, DOCUMENT = DOCUMENT, kw.get("file_path", "unknown_document")
                        try:
                            return await original_insert(*a, **kw)
                        finally:
                            DOCUMENT = previous
                    self.rag.insert_content_list = scoped_insert
                return ready

            async def insert_content_list_debug_v1(self, path):
                try:
                    summary = await super().insert_content_list_debug_v1(path)
                    complete = bool(summary and not summary.get("failed"))
                    if self.execution_controller is not None:
                        await self.execution_controller.finish(success=complete)
                    return summary
                except BaseException:
                    if self.execution_controller is not None:
                        await self.execution_controller.finish(success=False)
                    raise

        code_manifest = {}
        for path in sorted(source.rglob("*")):
            if not path.is_file() or any(p in {".run", "__pycache__", ".git"} for p in path.relative_to(source).parts):
                continue
            if path.suffix == ".py" or path.name in {"baseline.cloud-optimized.env", "requirements.txt", "pyproject.toml"}:
                code_manifest[str(path.relative_to(source))] = sha(path)
        save(out / "source_manifest.json", code_manifest)
        adapter_before = sha(LAB / "structural_execution.py") if args.arm == "execution" else None
        module.VLLMRAGIntegration = Observed
        success = await asyncio.wait_for(module.main(), timeout=args.timeout)
        for instance in instances:
            if instance.rag:
                await instance.rag.finalize_storages()
        # A completed write is not sufficient: the graph must reopen cleanly.
        import networkx as nx
        graph = nx.read_graphml(out / "storage/graph_chunk_entity_relation.graphml")
        for relative, expected_sha in code_manifest.items():
            if sha(source / relative) != expected_sha:
                raise RuntimeError("Source changed during the measured build")
        if adapter_before is not None and sha(LAB / "structural_execution.py") != adapter_before:
            raise RuntimeError("Execution adapter changed during the measured build")
        elapsed = time.perf_counter() - build_started
        if not success:
            raise RuntimeError("Build reported incomplete")
        storage = out / "storage"
        chunks = json.loads((storage / "kv_store_text_chunks.json").read_text())
        statuses = json.loads((storage / "kv_store_doc_status.json").read_text())
        counts = dict(chunks=len(chunks), modal_chunks=sum(bool(r.get("is_multimodal")) for r in chunks.values()),
                      documents=len(statuses), processed=sum(r.get("status") == "processed" for r in statuses.values()))
        for kind in ("chunks", "entities", "relationships"):
            vector = json.loads((storage / ("vdb_" + kind + ".json")).read_text())
            counts[kind + "_vectors"] = len(vector["data"])
        if counts["processed"] != len(manifest) or counts["chunks_vectors"] != len(chunks):
            raise RuntimeError("Document or chunk vector completeness failed")
        expected_modal = sum(sum(v for k, v in row["types"].items() if k != "text") for row in manifest)
        observed_modal = len({(r["full_doc_id"], r["source_item_index"]) for r in chunks.values() if r.get("is_multimodal")})
        if observed_modal != expected_modal:
            raise RuntimeError("Multimodal chunk completeness failed")
        logical = metrics.snapshot()
        result = dict(success=True, arm=args.arm, cold_start=True, wall_seconds=elapsed,
                      runner_seconds=time.perf_counter()-runner_started, counts=counts,
                      input_manifest=manifest, models={name: available[name]["digest"] for name in MODELS},
                      profile_sha256=sha(config), source_root=str(source),
                      source_manifest_sha256=sha(out / "source_manifest.json"),
                      logical_metrics=logical, actual_provider_calls=transport_records,
                      structural_profile=getattr(instances[0], "structural_profile", None),
                      execution_stats=(instances[0].execution_controller.snapshot()
                                       if instances[0].execution_controller else None),
                      checkpoint_documents=args.checkpoint_documents if args.arm == "execution" else 1,
                      execution_adapter_sha256=adapter_before, flush_callbacks=flush_records,
                      grouped_stats=getattr(instances[0], "group_stats", None),
                      grouped_profile=getattr(instances[0], "group_profile", None),
                      source_paths_verified=True, graph_reopened=True, paid_provider_calls=0,
                      limitations=["Matched model-cold local sample; not official competition timing.",
                                   "No answer accuracy measured. This comparison changes execution only; index equality is audited separately.",
                                   "Phase labels use the serial document stage active at request start."])
        save(out / "storage_callbacks.json", flush_records)
        save(out / "result.json", result)
        print("BENCHMARK_PASS", args.name, round(elapsed, 3), counts, flush=True)
    except BaseException as exc:
        failure = dict(success=False, error_type=type(exc).__name__, error=str(exc),
                       runner_seconds=time.perf_counter()-runner_started,
                       provider_calls=transport_records, metrics=metrics.snapshot() if metrics else None)
        save(out / "failure.json", failure)
        raise
    finally:
        if failure is not None:
            for instance in instances:
                controller = getattr(instance, "execution_controller", None)
                if controller is not None:
                    await controller.finish(success=False)
        if bridge is not None:
            bridge.terminate()
            try:
                bridge.wait(timeout=15)
            except subprocess.TimeoutExpired:
                bridge.kill()
                bridge.wait()
        if bridge_log:
            bridge_log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["reference", "execution"], required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--documents", nargs="+", default=["energy_2497225"])
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--checkpoint-documents", type=int, default=10)
    args = parser.parse_args()
    if args.documents == ["all"]:
        args.documents = sorted(p.parent.parent.name for p in MASTER.glob("*/auto/*_content_list.json"))
        if not args.documents:
            raise RuntimeError("No source corpus found")
    asyncio.run(benchmark(args))
