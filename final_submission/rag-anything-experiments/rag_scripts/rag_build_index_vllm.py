"""Build the RAG index with the official flow.

Run exactly like the baseline:
    DOTENV_FILE=.env bash rag-anything-experiments/run.sh run_rag_build

Everything comes from the selected .env:
  DOC_FILE_PATH           MinerU output root; every *_content_list.json below it is indexed
  RAG_STORAGE             index output directory (documents already processed there are skipped,
                          exactly like the baseline builder)
  EMBEDDING_BINDING_HOST  OpenAI-compatible bge-m3 embedding service (e.g. vLLM on :8001)
  EMBEDDING_MODEL         served embedding model name
  BENCHMARK_NAME          build_time is written to {BENCHMARK_NAME}_results/timings.json

The index is a deterministic structural graph (no LLM calls during build). All chunk
texts of the corpus are embedded up front in large concurrent batches through the
embedding service; graph vectors are token-weighted means of their source chunks.
The reported build_time covers the whole process, input preparation included.
"""
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ENTRY_STARTED = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (str(HERE), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

# Index profile of the submitted RAG_STORAGE. Set before the env file is loaded; a value
# present in the env file takes precedence.
BUILD_DEFAULTS = {
    "BUILD_STRUCTURAL_GRAPH": "1",
    "BUILD_RAW_EVIDENCE_ONLY": "0",
    "BUILD_RAW_BULK_INSERT": "0",
    "LIGHT_BUILD_CHUNKS_ONLY": "0",
    "BUILD_COMPACT_GRAPH_DESCRIPTIONS": "0",
    "BUILD_GROUPED_GRAPH_EXTRACTION": "0",
    "BUILD_LLM_MAX_ASYNC": "1",
    "BUILD_EMBEDDING_BATCH_NUM": "1024",
    "MAX_CONCURRENT_FILES": "1",
    "TIKTOKEN_CACHE_DIR": str(ROOT / "tiktoken_cache"),
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare_inputs(parsed_root, destination):
    """Copy every content list with absolute image paths and OCR-artefact repair applied.

    The original MinerU output is never modified. Images that cannot be found keep their
    original reference (the baseline builder behaves the same way).
    """
    ocr_repair = load(ROOT / "raganything" / "ocr_repair.py", "submission_ocr_repair")
    root = Path(parsed_root).resolve(strict=True)
    sources = sorted(root.rglob("*_content_list.json"))
    if not sources:
        raise FileNotFoundError(f"No *_content_list.json files found under DOC_FILE_PATH={root}")
    names = [p.name[: -len("_content_list.json")] for p in sources]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate document names under DOC_FILE_PATH")
    loaded = {}
    for name, source in zip(names, sources):
        items = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError("Invalid content list: " + str(source))
        loaded[name] = (source, [item for item in items if isinstance(item, dict)])
    vocabulary = ocr_repair.build_vocabulary(
        text for name in names for text in ocr_repair.corpus_texts(loaded[name][1]))
    stats = dict(documents=len(names), images=0, missing_images=0, repaired_fields=0)
    destination = Path(destination)
    for name in names:
        source, items = loaded[name]
        for item in items:
            for key in ("img_path", "image_path"):
                if not item.get(key):
                    continue
                raw = Path(str(item[key]).replace("\\", "/"))
                options = [raw] if raw.is_absolute() else [source.parent / raw, root.parent / raw, root / raw,
                                                           source.parent / "images" / raw.name]
                found = next((p.resolve() for p in options if p.is_file()), None)
                if found is None:
                    stats["missing_images"] += 1
                    continue
                item[key] = str(found)
                stats["images"] += 1
        stats["repaired_fields"] += ocr_repair.repair_items(items, vocabulary)
        target = destination / name / "auto" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(items, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return stats


async def run():
    for key, value in BUILD_DEFAULTS.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("DOTENV_FILE", str(ROOT / ".env"))
    core = load(HERE / "build_core.py", "build_core")  # loads the env file
    import lightrag
    print(f"lightrag {lightrag.__version__} from {Path(lightrag.__file__).parent}", flush=True)
    for key, value in BUILD_DEFAULTS.items():
        os.environ.setdefault(key, value)

    Path(os.getenv("LOG_DIR") or ".").mkdir(parents=True, exist_ok=True)
    storage = Path(os.getenv("RAG_STORAGE", "./RAG_STORAGE")).resolve()
    parsed = Path(core.doc_file_path).resolve()
    prepared = Path(os.getenv("BUILD_PREPARED_INPUTS", str(storage.parent / (storage.name + "_build_inputs")))).resolve()
    if prepared == parsed or prepared.is_relative_to(storage) or parsed.is_relative_to(prepared):
        raise ValueError("Prepared input directory must be separate from DOC_FILE_PATH and RAG_STORAGE")
    # Always a real cold build: an existing index in RAG_STORAGE (for example the bundled one)
    # is moved aside, never reused, so build_time measures building the whole corpus.
    if storage.exists() and any(storage.iterdir()):
        aside = storage.parent / f"{storage.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}"
        storage.rename(aside)
        print(f"Existing index moved aside (not reused): {storage} -> {aside}", flush=True)
    if prepared.exists():
        import shutil
        shutil.rmtree(prepared)
    started = time.perf_counter()
    stats = prepare_inputs(parsed, prepared)
    print(f"Prepared {stats['documents']} documents ({stats['images']} images, "
          f"{stats['missing_images']} unresolved, {stats['repaired_fields']} OCR repairs) "
          f"in {time.perf_counter() - started:.1f}s -> {prepared}", flush=True)
    core.doc_file_path = str(prepared)

    encoder_module = load(HERE / "http_global_encoder.py", "http_global_encoder")
    encoder = encoder_module.install(core)
    checkpoints = load(HERE / "structural_execution.py", "structural_execution")
    batched_class = core.VLLMRAGIntegration
    every = int(os.getenv("BUILD_CHECKPOINT_DOCUMENTS", "1000000"))

    class Integration(batched_class):
        async def initialize_rag(self):
            ready = await super().initialize_rag()
            self.controller = None
            if ready and self.rag is not None:
                self.controller = checkpoints.enable_deferred_checkpoints(self.rag, checkpoint_documents=every)
            return ready

        async def insert_content_list_debug_v1(self, path):
            summary = None
            try:
                summary = await super().insert_content_list_debug_v1(path)
                return summary
            finally:
                if getattr(self, "controller", None) is not None:
                    await self.controller.finish(success=bool(summary and not summary.get("failed")))
                    self.controller = None

    core.VLLMRAGIntegration = Integration
    try:
        ok = await core.main()
    finally:
        print("Embedding service stats: " + json.dumps(encoder.snapshot(), ensure_ascii=False), flush=True)
        await encoder.aclose()
    if not ok:
        return False
    # Record the build-time locations so the query side can relocate a copied index.
    if (storage / "vdb_chunks.json").is_file():
        (storage / "relocation.json").write_text(json.dumps(
            {"parsed": str(parsed), "prepared": str(prepared), "storage": str(storage)}, ensure_ascii=False, indent=2))
    timings_file = Path(core.BENCHMARK_RESULTS_DIR) / "timings.json"
    if timings_file.is_file():
        timings = json.loads(timings_file.read_text())
        if "build_time" in timings:
            # Report the whole entry wall time (input preparation and process start included).
            timings["build_time"] = round(time.time() - ENTRY_STARTED, 2)
            timings_file.write_text(json.dumps(timings, indent=2))
            print(f"Total build time (whole entry): {timings['build_time']:.2f}s -> {timings_file}", flush=True)
    return True


def main():
    success = asyncio.run(run())
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
