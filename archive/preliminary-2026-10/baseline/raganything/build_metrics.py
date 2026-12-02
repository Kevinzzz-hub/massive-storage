"""Build-only observations; wrapper counts are logical calls, not provider requests."""
from __future__ import annotations

import contextvars
import functools
import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import threading
import time
import uuid

_SECRET_NAMES = {"api_key", "authorization", "password", "secret", "access_token",
                 "refresh_token", "token", "headers"}


def _digest_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, (list, tuple)):
        return [_digest_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _digest_value(item) for key, item in sorted(value.items(), key=lambda p: str(p[0]))
                if str(key).lower() not in _SECRET_NAMES
                and not str(key).lower().endswith(("_api_key", "_password", "_secret", "_token"))}
    return {"type": type(value).__module__ + "." + type(value).__qualname__}


def _inputs(args, kwargs):
    """Hash payloads, count text/images, and never retain or log payloads."""
    result = {"input_texts": 0, "input_chars": 0, "input_images": 0}
    def text(value):
        if isinstance(value, str):
            result["input_texts"] += 1
            result["input_chars"] += len(value)
    def messages(value):
        if not isinstance(value, (list, tuple)):
            return
        for message in value:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                text(content)
            elif isinstance(content, (list, tuple)):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            text(part.get("text"))
                        elif part.get("type") in {"image_url", "input_image"}:
                            result["input_images"] += 1
    for arg in args:
        if isinstance(arg, str):
            text(arg)
        elif isinstance(arg, (list, tuple)) and all(isinstance(v, str) for v in arg):
            for value in arg:
                text(value)
    for key in ("prompt", "system_prompt"):
        text(kwargs.get(key))
    for key in ("texts", "input"):
        value = kwargs.get(key)
        if isinstance(value, str):
            text(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                text(item)
    for key in ("messages", "history_messages"):
        messages(kwargs.get(key))
    if kwargs.get("image_data"):
        result["input_images"] += 1
    encoded = json.dumps(_digest_value({"args": args, "kwargs": kwargs}),
                         sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    result["input_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result


def _usage(result):
    usage = result.get("usage") if isinstance(result, dict) else getattr(result, "usage", None)
    observed = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens"):
        value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            observed[key] = value
    return observed


def _union_seconds(intervals):
    total = 0.0
    end = None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


class BuildMetrics:
    """Append safe JSONL and retain task-local stage/document labels.

    sum_call_seconds includes concurrent overlap and waiting inside wrappers.
    union_busy_seconds is the union of logical-call intervals, not GPU time.
    Provider requests, retries inside an SDK and cache misses require a separate
    transport observer; they are deliberately not inferred here.
    """
    def __init__(self, jsonl_path=None, *, clock=time.perf_counter):
        self.run_id = uuid.uuid4().hex
        self._clock = clock
        self._origin = clock()
        self._lock = threading.RLock()
        self._context = contextvars.ContextVar("build_metrics_" + self.run_id, default={})
        self._calls = defaultdict(list)
        self._stages = defaultdict(list)
        self._active = {}
        self._retry_events = 0
        self.path = Path(jsonl_path) if jsonl_path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write({"event": "run_start"})

    def _now(self):
        return self._clock() - self._origin

    def _write(self, fields):
        event = {"run_id": self.run_id, "elapsed_seconds": self._now(), **fields}
        if self.path:
            with self._lock, self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
        return event

    @contextmanager
    def scope(self, *, stage=None, document_id=None, attempt=None):
        labels = dict(self._context.get())
        if stage is not None:
            labels["stage"] = str(stage)
        if document_id is not None:
            labels["document_id"] = str(document_id)
        if attempt is not None:
            if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 1:
                raise ValueError("attempt must be a positive integer")
            labels["attempt"] = attempt
        token = self._context.set(labels)
        started = self._now()
        status = "ok"
        try:
            yield
        except BaseException as exc:
            status = "cancelled" if type(exc).__name__ == "CancelledError" else "error"
            raise
        finally:
            stopped = self._now()
            with self._lock:
                if stage is not None:
                    self._stages[str(stage)].append((started, stopped))
                self._write({"event": "stage_end", **labels, "status": status,
                             "duration_seconds": stopped - started})
            self._context.reset(token)

    def event(self, name, *, kind=None, attempt=None, count=None, status=None):
        fields = {"event": str(name), **self._context.get()}
        for key, value in (("kind", kind), ("attempt", attempt), ("count", count), ("status", status)):
            if value is not None:
                if not isinstance(value, (str, int, float, bool)):
                    raise TypeError("event fields must be scalar")
                fields[key] = value
        with self._lock:
            if name == "retry":
                self._retry_events += 1
            return self._write(fields)

    def wrap_async(self, function, *, kind, stage=None):
        @functools.wraps(function)
        async def observed(*args, **kwargs):
            labels = dict(self._context.get())
            if stage is not None:
                labels["stage"] = str(stage)
            call_id = uuid.uuid4().hex
            started = self._now()
            summary = _inputs(args, kwargs)
            with self._lock:
                self._active[call_id] = (str(kind), started)
                self._write({"event": "logical_call_start", "call_id": call_id,
                             "kind": str(kind), **labels, **summary})
            status, error_type, result = "ok", None, None
            try:
                result = await function(*args, **kwargs)
                return result
            except BaseException as exc:
                status = "cancelled" if type(exc).__name__ == "CancelledError" else "error"
                error_type = type(exc).__name__
                raise
            finally:
                stopped = self._now()
                record = {"kind": str(kind), **labels, **summary, "status": status,
                          "start_seconds": started, "stop_seconds": stopped,
                          "duration_seconds": stopped - started,
                          "output_chars": len(result) if isinstance(result, str) else 0}
                usage = _usage(result)
                if usage:
                    record["observed_usage"] = usage
                if error_type:
                    record["error_type"] = error_type
                with self._lock:
                    self._active.pop(call_id, None)
                    self._calls[str(kind)].append(record)
                    self._write({"event": "logical_call_end", "call_id": call_id, **record})
        return observed

    def snapshot(self):
        with self._lock:
            groups = {key: list(value) for key, value in self._calls.items()}
            stages = {key: list(value) for key, value in self._stages.items()}
            pending = len(self._active)
            retries = self._retry_events
        logical = {}
        for kind, calls in groups.items():
            observed_usage = defaultdict(int)
            for call in calls:
                for key, value in call.get("observed_usage", {}).items():
                    observed_usage[key] += value
            logical[kind] = {
                "count": len(calls),
                "success": sum(c["status"] == "ok" for c in calls),
                "errors": sum(c["status"] == "error" for c in calls),
                "cancelled": sum(c["status"] == "cancelled" for c in calls),
                **{key: sum(c[key] for c in calls) for key in
                   ("input_texts", "input_chars", "input_images", "output_chars")},
                "sum_call_seconds": sum(c["duration_seconds"] for c in calls),
                "union_busy_seconds": _union_seconds([(c["start_seconds"], c["stop_seconds"]) for c in calls]),
                "observed_usage_calls": sum("observed_usage" in c for c in calls),
                "observed_usage": dict(observed_usage),
            }
        all_intervals = [(c["start_seconds"], c["stop_seconds"]) for calls in groups.values() for c in calls]
        return {
            "run_id": self.run_id, "wall_seconds": self._now(),
            "logical_calls": logical, "pending_logical_calls": pending,
            "explicit_retry_events": retries,
            "all_calls_union_busy_seconds": _union_seconds(all_intervals),
            "stages": {key: {"count": len(value), "sum_seconds": sum(b-a for a,b in value),
                             "union_seconds": _union_seconds(value)} for key, value in stages.items()},
            "count_semantics": "logical wrapper attempts; not provider HTTP requests or cache misses",
            "time_semantics": "wall is elapsed; sums overlap; unions are busy intervals including waits, not GPU time",
            "token_semantics": "only usage explicitly exposed by return values; absent usage is unknown, not zero usage",
        }
