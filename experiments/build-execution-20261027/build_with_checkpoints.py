"""Run the frozen structural builder with strictly checked deferred checkpoints.

A separate entry point keeps the teammate's published source unchanged. The
normal builder's own timings include the final checkpoint before main returns.
No cloud provider transport is permitted.
"""
import argparse
import asyncio
import importlib.util
import os
from pathlib import Path
import sys
from urllib.parse import urlparse

LAB = Path(__file__).resolve().parent

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

async def run(args):
    source = args.source.resolve()
    config = args.config.resolve()
    if not config.is_file() or not source.is_dir():
        raise FileNotFoundError("Require an existing source directory and explicit config")
    os.environ["DOTENV_FILE"] = str(config)
    os.chdir(source)
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(source / "rag-anything-experiments/rag_scripts"))
    import httpx
    original_send = httpx.AsyncClient.send
    async def guarded_send(client, request, *a, **kw):
        if (request.url.scheme != "http" or request.url.host not in {"127.0.0.1", "localhost"}
                or not request.url.path.endswith("/embeddings")):
            raise RuntimeError("Execution wrapper permits only local embedding requests")
        return await original_send(client, request, *a, **kw)
    httpx.AsyncClient.send = guarded_send
    builder = load(source / "rag-anything-experiments/rag_scripts/rag_build_index_vllm.py",
                   "checkpoint_build_entry")
    if os.environ.get("BUILD_STRUCTURAL_GRAPH") != "1":
        raise RuntimeError("Deferred checkpoints require the explicit structural graph profile")
    execution = load(LAB / "structural_execution.py", "checkpoint_execution_adapter")
    base = builder.VLLMRAGIntegration
    instances = []
    class Integration(base):
        async def initialize_rag(self):
            self.execution_controller = None
            success = await super().initialize_rag()
            if success:
                self.execution_controller = execution.enable_deferred_checkpoints(
                    self.rag, checkpoint_documents=args.checkpoint_documents)
                instances.append(self)
            return success
        async def insert_content_list_debug_v1(self, path):
            try:
                summary = await super().insert_content_list_debug_v1(path)
                await self.execution_controller.finish(
                    success=bool(summary and not summary.get("failed")))
                return summary
            except BaseException:
                await self.execution_controller.finish(success=False)
                raise
    builder.VLLMRAGIntegration = Integration
    complete = False
    try:
        complete = bool(await builder.main())
        if not complete:
            raise RuntimeError("Checkpoint build did not complete")
        import networkx as nx
        for instance in instances:
            await instance.rag.finalize_storages()
            graph = Path(instance.config.working_dir) / "graph_chunk_entity_relation.graphml"
            nx.read_graphml(graph)
            print("CHECKPOINT_BUILD_COMPLETE", instance.execution_controller.snapshot())
    finally:
        if not complete:
            for instance in instances:
                await instance.execution_controller.finish(success=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=LAB / "execution_source/baseline")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint-documents", type=int, default=10)
    asyncio.run(run(parser.parse_args()))
