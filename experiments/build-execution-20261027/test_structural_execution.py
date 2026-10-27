"""Offline persistence/cancellation regression tests for the instance adapter.

Run: python -m unittest discover -s .run/build_execution_20261027
     -p test_structural_execution.py -v

No model, embedding provider, network, or production data is used. The status
storage double calls its current callback from upsert, matching installed
JsonDocStatusStorage; False is a real NanoVectorDB persistence-failure contract.
"""
import asyncio
from copy import deepcopy
from enum import Enum
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "structural_execution_under_test", HERE / "structural_execution.py")
ADAPTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ADAPTER)


class Storage:
    def __init__(self, name, root, events):
        self.name, self.root, self.events = name, root, events
        self.data, self.persisted = {}, {}
        self.calls = 0
        self.outcome = None
        self.entered = self.release = None

    async def upsert(self, rows):
        self.data.update(deepcopy(rows))

    async def index_done_callback(self):
        self.calls += 1
        self.events.append(("callback_start", self.name))
        if self.entered is not None:
            self.entered.set()
            await self.release.wait()
        outcome = self.outcome
        if callable(outcome):
            outcome = outcome(self)
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is False:
            self.events.append(("callback_false", self.name))
            return False
        self.persisted = deepcopy(self.data)
        (self.root / (self.name + ".json")).write_text(json.dumps(self.persisted))
        self.events.append(("persist", self.name, deepcopy(self.persisted)))
        return outcome


class StatusStorage(Storage):
    async def upsert(self, rows):
        # Installed JsonDocStatusStorage mutates memory then awaits the currently
        # installed callback, even via a saved bound original upsert reference.
        self.events.append(("status_upsert", deepcopy(rows)))
        await super().upsert(rows)
        await self.index_done_callback()


class FakeRag:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.events = root, []
        self.config = SimpleNamespace(working_dir=str(root))
        self.lightrag = SimpleNamespace()
        for name in ADAPTER.FIELDS:
            cls = StatusStorage if name == "doc_status" else Storage
            setattr(self.lightrag, name, cls(name, root, self.events))
        self.lightrag._insert_done = self.original_insert_done
        self.insert_calls = 0
        self.inventory_error = None
        self.insert_entered = self.insert_release = None
        (root / "structural_graph.json").write_text(json.dumps({
            "mode": "structural_graph",
            "graph_string_encoding": "xml_controls_backslash_v1",
        }))

    async def original_insert_done(self):
        for name in ADAPTER.FIELDS:
            await getattr(self.lightrag, name).index_done_callback()

    async def insert_content_list(self, doc_id, *, row=None):
        self.insert_calls += 1
        row = deepcopy(row or {"status": "processed", "chunks_list": [doc_id],
                               "metadata": {"nested": [doc_id]}})
        try:
            for name in ADAPTER.FIELDS:
                if name != "doc_status":
                    await getattr(self.lightrag, name).upsert({doc_id: {"id": doc_id}})
            await self.lightrag.doc_status.upsert({doc_id: row})
            await self.lightrag._insert_done()
            if self.insert_entered is not None:
                self.insert_entered.set()
                await self.insert_release.wait()
            if self.inventory_error:
                raise self.inventory_error
            folder = self.root / "structural_source_inventory"
            folder.mkdir(exist_ok=True)
            (folder / (doc_id + ".json")).write_text(json.dumps({"source_items": [doc_id]}))
            self.events.append(("inventory", doc_id))
        except BaseException:
            # Match insert_structural's failure handler, including cancellation.
            await self.lightrag.doc_status.upsert({doc_id: {"status": "failed"}})
            await self.lightrag.doc_status.index_done_callback()
            raise
        return {"inserted": doc_id}


class DeferredCheckpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="structural_checkpoint_test_")
        self.root = Path(self.temp.name)
        self.rag = FakeRag(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def install(self, limit=10):
        return ADAPTER.enable_deferred_checkpoints(self.rag, limit)

    def statuses(self):
        return {key: row["status"] for key, row in
                self.rag.lightrag.doc_status.persisted.items()}

    def assert_aborted(self, controller, *docs):
        self.assertTrue(controller.closed)
        self.assertTrue(controller.failed)
        self.assertEqual(controller.committed_documents, 0)
        self.assertEqual(controller.pending, {})
        self.assertEqual(controller.completed_inserts, set())
        for doc in docs:
            self.assertEqual(self.statuses()[doc], "failed")

    async def test_full_batch_and_tail_publish_only_after_persistence_and_inventory(self):
        controller = self.install()
        for index in range(9):
            self.assertEqual(await self.rag.insert_content_list(str(index)),
                             {"inserted": str(index)})
        self.assertEqual(set(self.statuses().values()), {"processing"})
        self.assertEqual(controller.checkpoint_attempts, 0)
        self.assertTrue(all(getattr(self.rag.lightrag, name).calls == 0
                            for name in ADAPTER.FIELDS if name != "doc_status"))
        await self.rag.insert_content_list("9")
        self.assertEqual(set(self.statuses().values()), {"processed"})
        self.assertEqual(controller.committed_documents, 10)
        await self.rag.insert_content_list("tail")
        self.assertEqual(self.statuses()["tail"], "processing")
        await controller.finish(True)
        self.assertEqual(self.statuses()["tail"], "processed")
        self.assertEqual([row["documents"] for row in controller.checkpoints], [10, 1])
        self.assertEqual(controller.requested_flushes, 11)
        # Every publication follows durable callbacks and original inventories.
        for index, event in enumerate(self.rag.events):
            if event[0] != "status_upsert":
                continue
            docs = {doc for doc, row in event[1].items() if row["status"] == "processed"}
            if not docs:
                continue
            prefix = self.rag.events[:index]
            for doc in docs:
                self.assertIn(("inventory", doc), prefix)
            for name in ADAPTER.FIELDS:
                self.assertTrue(any(prior[0] == "persist" and prior[1] == name
                                    and docs <= set(prior[2]) for prior in prefix), name)

    async def test_checkpoint_false_and_exception_never_commit(self):
        for outcome in (False, OSError("simulated save failure")):
            with self.subTest(outcome=repr(outcome)):
                self.rag = FakeRag(self.root)
                controller = self.install(1)
                self.rag.lightrag.chunks_vdb.outcome = outcome
                with self.assertRaisesRegex(RuntimeError, "chunks_vdb"):
                    await self.rag.insert_content_list("doc")
                self.assert_aborted(controller, "doc")
                self.assertEqual(controller.checkpoint_attempts, 1)
                self.assertEqual(controller.checkpoints, [])
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    await self.rag.insert_content_list("later")

    async def test_inventory_failure_aborts_prior_and_current_document(self):
        controller = self.install()
        await self.rag.insert_content_list("prior")
        self.rag.inventory_error = OSError("inventory disk full")
        with self.assertRaisesRegex(OSError, "inventory disk full"):
            await self.rag.insert_content_list("current")
        self.assert_aborted(controller, "prior", "current")
        self.assertEqual(controller.checkpoint_attempts, 0)
        self.assertFalse((self.root / "structural_source_inventory/current.json").exists())

    async def test_cancel_original_insert_aborts_batch(self):
        controller = self.install()
        await self.rag.insert_content_list("prior")
        self.rag.insert_entered, self.rag.insert_release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(self.rag.insert_content_list("current"))
        await asyncio.wait_for(self.rag.insert_entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_aborted(controller, "prior", "current")
        self.assertFalse(controller.inflight)

    async def test_cancel_checkpoint_aborts_batch(self):
        controller = self.install(1)
        storage = self.rag.lightrag.entities_vdb
        storage.entered, storage.release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(self.rag.insert_content_list("doc"))
        await asyncio.wait_for(storage.entered.wait(), 2)
        self.assertEqual(self.statuses()["doc"], "processing")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_aborted(controller, "doc")

    async def test_finish_false_marks_tail_failed_without_data_checkpoint(self):
        controller = self.install()
        await self.rag.insert_content_list("tail")
        await controller.finish(False)
        self.assert_aborted(controller, "tail")
        self.assertEqual(controller.checkpoint_attempts, 0)
        self.assertEqual(controller.failed_documents, 1)

    async def test_status_callback_false_is_checked_during_immediate_processing_save(self):
        controller = self.install()
        status = self.rag.lightrag.doc_status
        status.outcome = lambda storage: False if storage.calls == 1 else None
        with self.assertRaisesRegex(RuntimeError, "status persistence returned False"):
            await self.rag.insert_content_list("doc")
        self.assert_aborted(controller, "doc")
        self.assertEqual(controller.checkpoint_attempts, 0)

    async def test_status_callback_false_is_checked_during_processed_publication(self):
        controller = self.install()
        await self.rag.insert_content_list("doc")
        status = self.rag.lightrag.doc_status
        # call 1 saves processing; call 2 is the 12-store gather;
        # call 3 is the immediate callback inside original upsert(processed).
        status.outcome = lambda storage: False if storage.calls == 3 else None
        with self.assertRaisesRegex(RuntimeError, "status persistence returned False"):
            await controller.finish(True)
        self.assert_aborted(controller, "doc")
        self.assertEqual(controller.checkpoints, [])

    async def test_status_callback_false_in_checkpoint_gather_aborts(self):
        controller = self.install()
        await self.rag.insert_content_list("doc")
        status = self.rag.lightrag.doc_status
        status.outcome = lambda storage: False if storage.calls == 2 else None
        with self.assertRaisesRegex(RuntimeError, "doc_status"):
            await controller.finish(True)
        self.assert_aborted(controller, "doc")

    async def test_concurrent_insert_rejected_without_running_original_or_aborting_writer(self):
        controller = self.install()
        self.rag.insert_entered, self.rag.insert_release = asyncio.Event(), asyncio.Event()
        first = asyncio.create_task(self.rag.insert_content_list("first"))
        await asyncio.wait_for(self.rag.insert_entered.wait(), 2)
        with self.assertRaisesRegex(RuntimeError, "single insertion writer"):
            await self.rag.insert_content_list("second")
        with self.assertRaisesRegex(RuntimeError, "insert is running"):
            await controller.finish(True)
        self.assertFalse(controller.closed)
        self.assertEqual(self.rag.insert_calls, 1)
        self.rag.insert_release.set()
        await first
        await controller.finish(True)
        self.assertEqual(self.statuses(), {"first": "processed"})

    async def test_finish_success_is_idempotent_and_closes_insert(self):
        controller = self.install()
        await self.rag.insert_content_list("doc")
        await controller.finish(True)
        before = deepcopy(controller.snapshot())
        calls = self.rag.lightrag.doc_status.calls
        await controller.finish(True)
        await controller.finish(False)
        self.assertEqual(controller.snapshot(), before)
        self.assertEqual(self.rag.lightrag.doc_status.calls, calls)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await self.rag.insert_content_list("later")

    async def test_finish_failure_is_idempotent_and_cannot_be_promoted_to_success(self):
        controller = self.install()
        await self.rag.insert_content_list("doc")
        await controller.finish(False)
        before = deepcopy(controller.snapshot())
        await controller.finish(False)
        self.assertEqual(controller.snapshot(), before)
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            await controller.finish(True)

    async def test_cleanup_failure_is_reported_and_never_claimed_success(self):
        controller = self.install()
        await self.rag.insert_content_list("doc")
        self.rag.lightrag.doc_status.outcome = False
        with self.assertRaisesRegex(RuntimeError, "persist aborted"):
            await controller.finish(False)
        self.assertTrue(controller.closed)
        self.assertTrue(controller.failed)
        self.assertEqual(controller.cleanup_error_type, "RuntimeError")
        self.assertEqual(controller.committed_documents, 0)

    async def test_enum_status_and_nested_rows_are_copied(self):
        class DocStatus(str, Enum):
            PROCESSED = "processed"
        controller = self.install()
        row = {"status": DocStatus.PROCESSED, "metadata": {"nested": ["original"]}}
        await self.rag.insert_content_list("doc", row=row)
        row["metadata"]["nested"].append("caller mutation")
        self.rag.lightrag.doc_status.data["doc"]["metadata"]["nested"].append("storage mutation")
        self.assertEqual(controller.pending["doc"]["metadata"]["nested"], ["original"])
        await controller.finish(True)
        self.assertEqual(self.statuses()["doc"], "processed")

    async def test_no_pending_finish_is_noop_and_adapter_is_instance_only(self):
        other = FakeRag(self.root / "other")
        original = other.insert_content_list
        controller = self.install()
        self.assertIs(FakeRag.insert_content_list, controller.original_insert.__func__)
        self.assertEqual(other.insert_content_list, original)
        self.assertFalse(hasattr(other, "_deferred_checkpoints"))
        await controller.finish(True)
        self.assertEqual(controller.checkpoint_attempts, 0)
        self.assertTrue(controller.closed)

    def test_profile_errors_and_duplicate_install_fail_before_replacing_methods(self):
        original = self.rag.insert_content_list
        marker = self.root / "structural_graph.json"
        for profile in ({}, {"mode": "semantic_graph"},
                        {"mode": "structural_graph", "graph_string_encoding": "old"}):
            with self.subTest(profile=profile):
                marker.write_text(json.dumps(profile))
                with self.assertRaisesRegex(RuntimeError, "corrected structural graph profile"):
                    self.install()
                self.assertEqual(self.rag.insert_content_list, original)
        marker.write_text("not json")
        with self.assertRaises(json.JSONDecodeError):
            self.install()
        marker.unlink()
        with self.assertRaises(FileNotFoundError):
            self.install()
        self.rag = FakeRag(self.root)
        controller = self.install()
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            self.install()
        self.assertEqual(self.rag.insert_content_list, controller.insert)

    def test_invalid_checkpoint_count(self):
        for value in (False, True, 0, -1, 1.5, float("nan"), "10", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.install(value)


    async def test_real_json_status_upsert_uses_installed_callback_and_persists_each_stage(self):
        from types import MethodType
        from unittest.mock import AsyncMock, patch
        from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage

        status = self.rag.lightrag.doc_status
        status._storage_lock = asyncio.Lock()
        status._data = status.data
        status.namespace, status.workspace = "offline_status_test", ""
        status.upsert = MethodType(JsonDocStatusStorage.upsert, status)
        with patch("lightrag.kg.json_doc_status_impl.set_all_update_flags",
                   new_callable=AsyncMock) as flags:
            controller = self.install(1)
            await self.rag.insert_content_list("doc")
            self.assertEqual(self.statuses(), {"doc": "processed"})
            self.assertEqual(controller.committed_documents, 1)
            self.assertEqual(status.calls, 3)
            self.assertEqual(flags.await_count, 2)
            self.assertEqual(status.data["doc"]["chunks_list"], ["doc"])

    async def test_real_nano_callback_converts_save_exception_to_false_and_aborts_adapter(self):
        from types import MethodType
        from unittest.mock import Mock
        from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage

        storage = self.rag.lightrag.chunks_vdb
        storage._storage_lock = asyncio.Lock()
        storage.storage_updated = SimpleNamespace(value=False)
        storage._client = SimpleNamespace(save=Mock(side_effect=OSError("offline disk full")))
        storage.namespace, storage.workspace = "offline_nano_test", ""
        storage.index_done_callback = MethodType(NanoVectorDBStorage.index_done_callback, storage)
        controller = self.install(1)
        with self.assertRaisesRegex(RuntimeError, "chunks_vdb"):
            await self.rag.insert_content_list("doc")
        storage._client.save.assert_called_once()
        self.assert_aborted(controller, "doc")


    async def test_previous_checkpoint_survives_later_tail_abort(self):
        controller = self.install(1)
        await self.rag.insert_content_list("committed")
        controller.limit = 10
        await self.rag.insert_content_list("tail")
        await controller.finish(False)
        self.assertEqual(self.statuses(), {"committed": "processed", "tail": "failed"})
        self.assertEqual(controller.committed_documents, 1)
        self.assertEqual(controller.failed_documents, 1)
        self.assertEqual([row["documents"] for row in controller.checkpoints], [1])
        self.assertTrue(controller.closed)

    async def test_cancel_finish_checkpoint_aborts_tail(self):
        controller = self.install()
        await self.rag.insert_content_list("doc")
        storage = self.rag.lightrag.entities_vdb
        storage.entered, storage.release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(controller.finish(True))
        await asyncio.wait_for(storage.entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_aborted(controller, "doc")


if __name__ == "__main__":
    unittest.main(verbosity=2)

