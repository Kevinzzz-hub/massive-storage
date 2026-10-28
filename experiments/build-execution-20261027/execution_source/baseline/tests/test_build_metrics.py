import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

# Direct module loading keeps this observer's tests independent of model packages.
MODULE = Path(__file__).resolve().parents[1] / "raganything" / "build_metrics.py"
spec = importlib.util.spec_from_file_location("standalone_build_metrics", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
BuildMetrics = module.BuildMetrics


class ManualClock:
    def __init__(self):
        self.value = 0.0
    def __call__(self):
        return self.value


class MetricsTests(unittest.IsolatedAsyncioTestCase):
    async def test_return_inputs_and_sensitive_payloads_are_preserved_but_not_logged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            metrics = BuildMetrics(path)
            messages = [{"role": "user", "content": [
                {"type": "text", "text": "PRIVATE SOURCE PARAGRAPH"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,PRIVATE_IMAGE"}},
            ]}]
            original = copy.deepcopy(messages)
            returned = object()
            received = []
            async def fn(prompt, **kwargs):
                received.append((prompt, kwargs))
                return returned
            wrapped = metrics.wrap_async(fn, kind="vlm")
            result = await wrapped("PRIVATE QUESTION", messages=messages, api_key="PRIVATE_API_KEY")
            self.assertIs(result, returned)
            self.assertEqual(messages, original)
            self.assertEqual(received[0][0], "PRIVATE QUESTION")
            self.assertEqual(received[0][1]["api_key"], "PRIVATE_API_KEY")
            log = path.read_text()
            for value in ("PRIVATE SOURCE", "PRIVATE QUESTION", "PRIVATE_IMAGE", "PRIVATE_API_KEY"):
                self.assertNotIn(value, log)
            events = [json.loads(line) for line in log.splitlines()]
            end = next(event for event in events if event["event"] == "logical_call_end")
            self.assertEqual(end["input_images"], 1)
            self.assertEqual(end["input_texts"], 2)
            self.assertEqual(len(end["input_sha256"]), 64)

    async def test_context_isolation_across_overlapping_documents_and_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            metrics = BuildMetrics(path)
            rendezvous = asyncio.Event()
            entered = 0
            async def fn(text):
                nonlocal entered
                entered += 1
                if entered == 2:
                    rendezvous.set()
                await rendezvous.wait()
                await asyncio.sleep(0)
                return text
            wrapped = metrics.wrap_async(fn, kind="llm")
            async def document(label):
                with metrics.scope(document_id=label, stage="doc-" + label):
                    await wrapped(label)
                    with metrics.scope(stage="nested"):
                        await wrapped(label)
                    await wrapped(label)
            await asyncio.gather(document("A"), document("B"))
            await wrapped("outside")
            events = [json.loads(line) for line in path.read_text().splitlines()]
            ends = [e for e in events if e["event"] == "logical_call_end"]
            self.assertEqual(len(ends), 7)
            for event in ends[:6]:
                label = event["document_id"]
                self.assertIn(label, {"A", "B"})
                self.assertIn(event["stage"], {"doc-" + label, "nested"})
            self.assertNotIn("document_id", ends[-1])
            self.assertNotIn("stage", ends[-1])
            self.assertEqual(metrics.snapshot()["pending_logical_calls"], 0)

    async def test_overlapping_calls_report_sum_and_union_without_claiming_gpu_time(self):
        clock = ManualClock()
        metrics = BuildMetrics(clock=clock)
        began_a, began_b = asyncio.Event(), asyncio.Event()
        end_a, end_b = asyncio.Event(), asyncio.Event()
        async def fn(which):
            (began_a if which == "a" else began_b).set()
            await (end_a if which == "a" else end_b).wait()
            return which
        wrapped = metrics.wrap_async(fn, kind="embedding")
        task_a = asyncio.create_task(wrapped("a"))
        await began_a.wait()
        clock.value = 1.0
        task_b = asyncio.create_task(wrapped("b"))
        await began_b.wait()
        clock.value = 3.0
        end_a.set()
        await task_a
        clock.value = 4.0
        end_b.set()
        await task_b
        result = metrics.snapshot()
        self.assertEqual(result["wall_seconds"], 4.0)
        self.assertEqual(result["logical_calls"]["embedding"]["sum_call_seconds"], 6.0)
        self.assertEqual(result["logical_calls"]["embedding"]["union_busy_seconds"], 4.0)
        self.assertIn("not GPU time", result["time_semantics"])
        self.assertIn("not provider HTTP", result["count_semantics"])

    async def test_failures_cancellation_and_explicit_retry_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            metrics = BuildMetrics(path)
            error = ValueError("SECRET IN PROVIDER ERROR")
            async def fail():
                raise error
            async def cancel():
                raise asyncio.CancelledError()
            with self.assertRaises(ValueError) as caught:
                await metrics.wrap_async(fail, kind="llm")()
            self.assertIs(caught.exception, error)
            with self.assertRaises(asyncio.CancelledError):
                await metrics.wrap_async(cancel, kind="llm")()
            with metrics.scope(document_id="A"):
                metrics.event("retry", kind="llm", attempt=2)
            summary = metrics.snapshot()
            self.assertEqual(summary["logical_calls"]["llm"]["errors"], 1)
            self.assertEqual(summary["logical_calls"]["llm"]["cancelled"], 1)
            self.assertEqual(summary["explicit_retry_events"], 1)
            self.assertEqual(summary["pending_logical_calls"], 0)
            self.assertNotIn("SECRET IN PROVIDER ERROR", path.read_text())

    async def test_usage_is_observed_only_and_string_response_stays_unknown(self):
        metrics = BuildMetrics()
        reply = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3, total_tokens=13))
        async def with_usage():
            return reply
        async def without_usage():
            return "answer"
        self.assertIs(await metrics.wrap_async(with_usage, kind="llm")(), reply)
        self.assertEqual(await metrics.wrap_async(without_usage, kind="llm")(), "answer")
        summary = metrics.snapshot()["logical_calls"]["llm"]
        self.assertEqual(summary["observed_usage_calls"], 1)
        self.assertEqual(summary["observed_usage"], {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13})
        self.assertIn("unknown", metrics.snapshot()["token_semantics"])

    async def test_embedding_text_count_and_request_fingerprint_excludes_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            metrics = BuildMetrics(path)
            async def embed(texts, **kwargs):
                return [[float(len(text))] for text in texts]
            wrapped = metrics.wrap_async(embed, kind="embedding")
            await wrapped(["one", "two"], api_key="KEY_A", headers={"Authorization": "Bearer A"})
            await wrapped(["one", "two"], api_key="KEY_B", headers={"Authorization": "Bearer B"})
            await wrapped(["one", "changed"], api_key="KEY_B")
            ends = [json.loads(line) for line in path.read_text().splitlines() if '"logical_call_end"' in line]
            self.assertEqual(ends[0]["input_texts"], 2)
            self.assertEqual(ends[0]["input_sha256"], ends[1]["input_sha256"])
            self.assertNotEqual(ends[0]["input_sha256"], ends[2]["input_sha256"])
            self.assertEqual(metrics.snapshot()["logical_calls"]["embedding"]["count"], 3)

    async def test_invalid_scope_attempt_does_not_replace_parent_context(self):
        metrics = BuildMetrics()
        with metrics.scope(stage="parent", document_id="doc"):
            with self.assertRaises(ValueError):
                with metrics.scope(stage="bad", attempt=0):
                    pass
            self.assertEqual(metrics._context.get(), {"stage": "parent", "document_id": "doc"})
        self.assertEqual(metrics._context.get(), {})


if __name__ == "__main__":
    unittest.main()
