"""Startup helpers for the build and query entry points."""

import logging
import os

from dotenv import load_dotenv


def load_startup_config():
    """Load the selected env file before importing RAGAnything or LightRAG."""
    selected_file = os.getenv("DOTENV_FILE")
    dotenv_file = selected_file or ".env"
    if not load_dotenv(dotenv_path=dotenv_file, override=True):
        raise FileNotFoundError(f"Configuration file is missing or empty: {dotenv_file}")
    return "DOTENV_FILE" if selected_file else ".env"


def log_effective_lightrag(rag, config_source, logger=None):
    """Record only numeric performance values from the constructed LightRAG."""
    logger = logger or logging.getLogger(__name__)
    fields = (
        "chunk_token_size",
        "chunk_overlap_token_size",
        "entity_extract_max_gleaning",
        "llm_model_max_async",
        "embedding_func_max_async",
        "embedding_batch_num",
        "max_parallel_insert",
    )
    actual = rag.lightrag
    if actual is None:
        raise RuntimeError("Cannot report LightRAG parameters before initialization")
    values = {name: getattr(actual, name, None) for name in fields}
    logger.info("event=lightrag_config source=%s effective=%s", config_source, values)
    return values
