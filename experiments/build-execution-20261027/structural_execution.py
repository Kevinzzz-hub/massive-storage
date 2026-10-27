"""Build-only checkpoints; no changes to chunking, graph plans or embeddings."""
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

FIELDS = ("full_docs", "doc_status", "text_chunks", "full_entities",
          "full_relations", "entity_chunks", "relation_chunks",
          "llm_response_cache", "entities_vdb", "relationships_vdb",
          "chunks_vdb", "chunk_entity_relation_graph")


class DeferredCheckpoints:
    def __init__(self, rag, checkpoint_documents=10):
        if not isinstance(checkpoint_documents, int) or isinstance(checkpoint_documents, bool) or checkpoint_documents < 1:
            raise ValueError("checkpoint_documents must be a positive integer")
        marker = Path(rag.config.working_dir) / "structural_graph.json"
        profile = json.loads(marker.read_text())
        if (profile.get("mode") != "structural_graph"
                or profile.get("graph_string_encoding") != "xml_controls_backslash_v1"):
            raise RuntimeError("Require the corrected structural graph profile")
        if getattr(rag, "_deferred_checkpoints", None) is not None:
            raise RuntimeError("Checkpoint controller already installed")
        self.rag, self.lr = rag, rag.lightrag
        self.limit = checkpoint_documents
        self.pending, self.completed_inserts = {}, set()
        self.inflight = self.closed = self.failed = False
        self.committed_documents = self.failed_documents = 0
        self.requested_flushes = self.checkpoint_attempts = 0
        self.checkpoints = []
        self.cleanup_error_type = None
        self.original_insert = rag.insert_content_list
        self.original_status_upsert = self.lr.doc_status.upsert
        self.original_status_callback = self.lr.doc_status.index_done_callback
        self.lr.doc_status.index_done_callback = self.checked_status_callback
        self.lr.doc_status.upsert = self.status_upsert
        self.lr._insert_done = self.defer_insert_done
        rag.insert_content_list = self.insert
        rag._deferred_checkpoints = self

    async def checked_status_callback(self, *a, **kw):
        result = await self.original_status_callback(*a, **kw)
        if result is False:
            raise RuntimeError("Document-status persistence returned False")
        return result

    async def status_upsert(self, data):
        translated = {}
        for key, row in data.items():
            status = getattr(row.get("status"), "value", row.get("status"))
            if status == "processed":
                self.pending[key] = deepcopy(row)
                translated[key] = deepcopy(row)
                translated[key]["status"] = "processing"
            else:
                translated[key] = deepcopy(row)
        return await self.original_status_upsert(translated)

    async def defer_insert_done(self, *a, **kw):
        if not self.inflight or self.closed:
            raise RuntimeError("Deferred flush used outside a serial structural insert")
        self.requested_flushes += 1

    async def insert(self, *a, **kw):
        if self.closed:
            raise RuntimeError("Checkpoint build controller is closed")
        if self.inflight:
            raise RuntimeError("Checkpoint adapter requires a single insertion writer")
        before = set(self.pending)
        self.inflight = True
        try:
            result = await self.original_insert(*a, **kw)
            added = set(self.pending) - before
            if len(added) != 1:
                raise RuntimeError("Expected one new completed structural document")
            # Original insert has now also written the complete raw inventory.
            self.completed_inserts.update(added)
            if len(self.completed_inserts) >= self.limit:
                await self.flush()
            return result
        except BaseException:
            await self.abort()
            raise
        finally:
            self.inflight = False

    async def flush(self):
        if not self.pending:
            return
        if set(self.pending) != self.completed_inserts:
            raise RuntimeError("Cannot commit unfinished structural documents")
        self.checkpoint_attempts += 1
        start = time.perf_counter()
        names, tasks = [], []
        for name in FIELDS:
            storage = getattr(self.lr, name, None)
            if storage is not None:
                names.append(name)
                tasks.append(storage.index_done_callback())
        results = await asyncio.gather(*tasks, return_exceptions=True)
        failed = [name for name, value in zip(names, results)
                  if value is False or isinstance(value, BaseException)]
        if failed:
            raise RuntimeError("Checkpoint persistence failed: " + ",".join(failed))
        # JsonDocStatusStorage.upsert persists immediately. Publish processed only
        # after every data store and each source inventory has succeeded.
        rows = deepcopy(self.pending)
        await self.original_status_upsert(rows)
        self.committed_documents += len(rows)
        self.checkpoints.append(dict(documents=len(rows), seconds=time.perf_counter()-start))
        self.pending.clear()
        self.completed_inserts.clear()

    async def abort(self):
        if self.closed:
            return
        self.failed = self.closed = True
        rows = deepcopy(self.pending)
        for row in rows.values():
            row["status"] = "failed"
            row["updated_at"] = datetime.now(timezone.utc).isoformat()
            row["error_msg"] = "Deferred build checkpoint aborted"
        self.failed_documents += len(rows)
        try:
            if rows:
                await self.original_status_upsert(rows)
        except BaseException as error:
            self.cleanup_error_type = type(error).__name__
        finally:
            self.pending.clear()
            self.completed_inserts.clear()

    async def finish(self, success):
        if self.closed:
            if success and self.failed:
                raise RuntimeError("Cannot complete an aborted checkpoint build")
            return
        if not success:
            await self.abort()
            if self.cleanup_error_type:
                raise RuntimeError("Failed to persist aborted document statuses")
            return
        if self.inflight:
            raise RuntimeError("Cannot finish while a structural insert is running")
        try:
            await self.flush()
            self.closed = True
        except BaseException:
            await self.abort()
            raise

    def snapshot(self):
        return dict(mode="deferred_structural_checkpoints", schema=1,
                    checkpoint_documents=self.limit,
                    requested_flushes=self.requested_flushes,
                    checkpoint_attempts=self.checkpoint_attempts,
                    completed_checkpoints=len(self.checkpoints),
                    committed_documents=self.committed_documents,
                    failed_documents=self.failed_documents,
                    pending_documents=len(self.pending), closed=self.closed,
                    failed=self.failed, cleanup_error_type=self.cleanup_error_type,
                    checkpoints=deepcopy(self.checkpoints),
                    plan_changes=False, embedding_input_changes=False,
                    crash_recovery="Only fully persisted checkpoints are processed.")


def enable_deferred_checkpoints(rag, checkpoint_documents=10):
    return DeferredCheckpoints(rag, checkpoint_documents)
