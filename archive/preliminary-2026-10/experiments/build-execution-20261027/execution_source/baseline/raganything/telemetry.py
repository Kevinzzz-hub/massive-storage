"""Request-local timing and completeness events for RAG operations."""
import json
import time
import uuid
from contextlib import contextmanager


class StageTelemetry:
    """Emit safe JSON events without state on a shared RAG instance."""

    def __init__(self, logger, operation, **fields):
        self.logger = logger
        self.operation = operation
        self.run_id = uuid.uuid4().hex[:12]
        self.fields = fields

    def emit(self, stage, status, duration_ms=None, **fields):
        event = {
            "event": "rag_stage",
            "operation": self.operation,
            "run_id": self.run_id,
            "stage": stage,
            "status": status,
            **self.fields,
            **fields,
        }
        if duration_ms is not None:
            event["duration_ms"] = round(duration_ms, 3)
        self.logger.info("%s", json.dumps(event, separators=(",", ":")))

    @contextmanager
    def stage(self, name, **fields):
        start = time.perf_counter()
        try:
            yield
        except BaseException:
            self.emit(name, "error", (time.perf_counter() - start) * 1000, **fields)
            raise
        else:
            self.emit(name, "ok", (time.perf_counter() - start) * 1000, **fields)