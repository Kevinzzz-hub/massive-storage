"""Load NanoVectorDB JSON without materializing its base64 matrix string.

Only deserialization changes: metadata, row order and float32 bytes are retained.
NanoVectorDB still performs its own normalization and query operations. Metadata
is read one row at a time; an individual metadata value must fit in memory.
The temporary matrix lives under the explicitly supplied cache directory and is
removed when its memory map is released (or immediately on a parsing error).
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import mmap
import os
from pathlib import Path
import re
import tempfile
from typing import Callable
import weakref

import numpy as np


logger = logging.getLogger(__name__)
_STRING_SPECIAL = re.compile(r'["\\\x00-\x1f]')
_WHITESPACE = " \t\r\n"


class _JSONReader:
    def __init__(self, source, chunk_chars: int):
        if chunk_chars < 1:
            raise ValueError("chunk_chars must be positive")
        self.source = source
        self.chunk_chars = chunk_chars
        self.buffer = ""
        self.position = 0
        self.eof = False
        self.decoder = json.JSONDecoder()

    def refill(self) -> bool:
        self.buffer = self.buffer[self.position :]
        self.position = 0
        part = self.source.read(self.chunk_chars)
        self.buffer += part
        self.eof = not part
        return bool(part)

    def peek(self) -> str:
        while True:
            while self.position < len(self.buffer):
                char = self.buffer[self.position]
                if char not in _WHITESPACE:
                    return char
                self.position += 1
            if self.eof or not self.refill():
                return ""

    def take(self, expected: str) -> None:
        if self.peek() != expected:
            raise ValueError(f"Expected {expected!r} in vector storage JSON")
        self.position += 1

    def chars(self, count: int) -> str:
        result = ""
        while len(result) < count:
            if self.position == len(self.buffer):
                if self.eof or not self.refill():
                    raise ValueError("Truncated JSON string")
            size = min(count - len(result), len(self.buffer) - self.position)
            result += self.buffer[self.position : self.position + size]
            self.position += size
        return result

    def value(self):
        if not self.peek():
            raise ValueError("Truncated vector storage JSON")
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError:
                if self.eof or not self.refill():
                    raise ValueError("Invalid or truncated vector storage JSON") from None
                continue
            # A number can end at a read boundary before its remaining digits.
            if end == len(self.buffer) and not self.eof:
                self.refill()
                continue
            self.position = end
            return value


class _Base64MatrixWriter:
    def __init__(self, output):
        self.output = output
        self.pending = b""
        self.padded = False
        self.byte_count = 0

    def write(self, text: str) -> None:
        if not text:
            return
        if self.padded:
            raise ValueError("Data after base64 matrix padding")
        try:
            data = self.pending + text.encode("ascii")
        except UnicodeEncodeError:
            raise ValueError("Matrix must contain ASCII base64") from None
        end = len(data) // 4 * 4
        block, self.pending = data[:end], data[end:]
        if not block:
            return
        try:
            decoded = base64.b64decode(block, validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("Invalid base64 matrix") from None
        self.padded = b"=" in block
        if self.padded and self.pending:
            raise ValueError("Data after base64 matrix padding")
        self.output.write(decoded)
        self.byte_count += len(decoded)

    def finish(self) -> int:
        if self.pending:
            raise ValueError("Incomplete base64 matrix")
        return self.byte_count


def _read_matrix(reader: _JSONReader, output) -> int:
    reader.take('"')
    writer = _Base64MatrixWriter(output)
    while True:
        if reader.position == len(reader.buffer):
            if reader.eof or not reader.refill():
                raise ValueError("Truncated matrix string")
        match = _STRING_SPECIAL.search(reader.buffer, reader.position)
        end = match.start() if match else len(reader.buffer)
        writer.write(reader.buffer[reader.position:end])
        reader.position = end
        if not match:
            continue
        char = reader.chars(1)
        if char == '"':
            return writer.finish()
        if char != "\\":
            raise ValueError("Unescaped control character in matrix string")
        escape = reader.chars(1)
        if escape == "u":
            escaped = "\\u" + reader.chars(4)
        else:
            escaped = "\\" + escape
        try:
            decoded = json.loads('"' + escaped + '"')
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON escape in matrix") from None
        writer.write(decoded)


def _read_rows(reader: _JSONReader) -> list[dict]:
    reader.take("[")
    rows = []
    if reader.peek() == "]":
        reader.take("]")
        return rows
    while True:
        row = reader.value()
        if not isinstance(row, dict):
            raise ValueError("Vector metadata rows must be JSON objects")
        rows.append(row)
        if reader.peek() == "]":
            reader.take("]")
            return rows
        reader.take(",")


def _release_matrix(mapping: mmap.mmap | None, path: str) -> None:
    if mapping is not None:
        mapping.close()
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def load_storage_streaming(file_name, cache_dir, *, chunk_chars: int = 64 * 1024):
    """Return NanoVectorDB storage with a temporary read-only float32 memmap.

    Missing source files return None, like nano_vectordb.dbs.load_storage.
    Invalid structure, dimensions, base64 or row/byte counts raise ValueError.
    The source file is never changed and no persistent derived cache is reused.
    """
    if not os.path.exists(file_name):
        return None
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    descriptor, matrix_path = tempfile.mkstemp(prefix="nanovdb-", suffix=".f32", dir=cache)
    mapping = None
    try:
        with os.fdopen(descriptor, "wb") as output, open(file_name, encoding="utf-8") as source:
            reader = _JSONReader(source, chunk_chars)
            reader.take("{")
            storage = {}
            matrix_bytes = None
            if reader.peek() != "}":
                while True:
                    key = reader.value()
                    if not isinstance(key, str) or key in storage:
                        raise ValueError("Invalid or duplicate vector storage key")
                    reader.take(":")
                    if key == "matrix":
                        matrix_bytes = _read_matrix(reader, output)
                        storage[key] = None
                    elif key == "data":
                        storage[key] = _read_rows(reader)
                    else:
                        storage[key] = reader.value()
                    if reader.peek() == "}":
                        break
                    reader.take(",")
            reader.take("}")
            if reader.peek():
                raise ValueError("Trailing content in vector storage JSON")
        if not {"embedding_dim", "data", "matrix"}.issubset(storage):
            raise ValueError("Missing vector storage fields")
        dimension = storage["embedding_dim"]
        if type(dimension) is not int or dimension < 1:
            raise ValueError("embedding_dim must be a positive integer")
        rows = len(storage["data"])
        if matrix_bytes != rows * dimension * np.dtype(np.float32).itemsize:
            raise ValueError("Matrix byte count does not match metadata rows and dimension")
        if rows:
            matrix = np.memmap(matrix_path, dtype=np.float32, mode="r", shape=(rows, dimension))
            mapping = matrix._mmap
            weakref.finalize(matrix, _release_matrix, mapping, matrix_path)
            storage["matrix"] = matrix
        else:
            storage["matrix"] = np.empty((0, dimension), dtype=np.float32)
            _release_matrix(None, matrix_path)
        logger.info("Stream-loaded %s data from %s", storage["matrix"].shape, file_name)
        return storage
    except BaseException:
        _release_matrix(mapping, matrix_path)
        raise


def install(cache_dir, *, min_file_bytes: int = 64 * 1024 * 1024) -> Callable[[], None]:
    """Patch only NanoVectorDB's loader; return a function restoring that patch.

    Small/missing files keep the package's original loader. Pass
    min_file_bytes=0 to exercise this path with small equivalence fixtures.
    """
    import nano_vectordb.dbs as dbs

    if min_file_bytes < 0:
        raise ValueError("min_file_bytes must not be negative")
    cache = Path(cache_dir).resolve()
    original = dbs.load_storage

    def loader(file_name):
        if not os.path.exists(file_name) or os.path.getsize(file_name) < min_file_bytes:
            return original(file_name)
        return load_storage_streaming(file_name, cache)

    dbs.load_storage = loader

    def uninstall() -> None:
        if dbs.load_storage is loader:
            dbs.load_storage = original

    return uninstall
