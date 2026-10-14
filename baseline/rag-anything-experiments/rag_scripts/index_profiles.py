"""Validate persisted index profiles before building or serving them."""

import json
import os
from pathlib import Path


def env_enabled(name):
    return os.getenv(name, "false").strip().lower() in ("1", "true", "yes", "on")


def chunks_only_marker(raw_modal=False):
    marker = {"schema": 1, "mode": "chunks_only", "query_mode": "naive"}
    if raw_modal:
        marker["modal_description_mode"] = "raw"
        marker["source_identity_schema"] = 1
    return marker


def load_chunks_only_profile(storage_dir):
    path = Path(storage_dir) / "chunks_only_index.json"
    if not path.exists():
        return None
    marker = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(marker, dict) or type(marker.get("schema")) is not int:
        raise RuntimeError(f"Unsupported chunks-only index marker: {path}")
    if marker == chunks_only_marker():
        return "generated"
    # Earlier local raw experiments remain readable, but cannot be extended
    # by the source-scoped writer below.
    legacy_raw = {**chunks_only_marker(), "modal_description_mode": "raw"}
    if marker == legacy_raw:
        return "raw"
    if marker == chunks_only_marker(raw_modal=True):
        if type(marker.get("source_identity_schema")) is not int:
            raise RuntimeError(f"Unsupported raw source identity schema: {path}")
        return "raw"
    raise RuntimeError(f"Unsupported chunks-only index marker: {path}")


def validate_build_profile(storage_dir, *, chunks_only, raw_modal):
    """Reject mixing full graphs, generated captions, and raw modal indexes."""
    storage = Path(storage_dir)
    if raw_modal and not chunks_only:
        raise RuntimeError("Raw-evidence indexing requires a chunks-only build")
    existing = load_chunks_only_profile(storage)
    if existing is not None:
        if not chunks_only:
            raise RuntimeError("Storage is a chunks-only index; select its build profile")
        if existing != ("raw" if raw_modal else "generated"):
            raise RuntimeError("Storage modal-description profile differs; use a new storage directory")
        if raw_modal:
            marker = json.loads((storage / "chunks_only_index.json").read_text(encoding="utf-8"))
            if marker != chunks_only_marker(raw_modal=True):
                raise RuntimeError("Raw source identity format differs; use a fresh storage directory")
    elif chunks_only and storage.exists() and any(storage.iterdir()):
        raise RuntimeError("Chunks-only build requires a fresh storage directory or its own marked index")
