"""Keep generated modal graph summaries from overriding source evidence.

Only the fenced entity/relationship JSON-lines in a retrieval prompt are edited.
Source fields, entity names, and ordinary text-derived graph facts stay intact.
"""

from __future__ import annotations

import json
import re
from typing import Any


_MODAL_TYPES = frozenset(
    {"image", "chart", "table", "equation", "formula", "figure", "diagram",
     "modal", "multimodal", "generic", "content", "generic_content"}
)
_OMITTED_DESCRIPTION = (
    "[Generated modal description omitted; use the original source image "
    "or raw source text.]"
)
_GRAPH_BLOCK = re.compile(
    r"(^[ \t]*(?:\#{1,6}[ \t]+)?Knowledge Graph Data[ \t]*"
    r"\((Entity|Relationship)\)[ \t]*:[ \t]*\r?\n"
    r"(?:[ \t]*\r?\n)*[ \t]*```json[ \t]*\r?\n)"
    r"(.*?)"
    r"(^[ \t]*```[ \t]*(?:\r?\n|$))",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_SOURCE_LINE = re.compile(
    r"^[ \t]*(?:image[ _]path|source(?:[ _](?:file|path|id))?|file[ _]path|"
    r"page(?:[ _](?:index|idx|number))?|captions?|footnotes?|structure|"
    r"table[ _](?:body|text)|latex|equation|raw[ _]text|ocr[ _]text|"
    r"source[ _]text)[ \t]*:",
    re.IGNORECASE,
)
_RAW_SOURCE_LINE = re.compile(
    r"^[ \t]*(?:structure|table[ _](?:body|text)|latex|equation|"
    r"raw[ _]text|ocr[ _]text|source[ _]text)[ \t]*:",
    re.IGNORECASE,
)
_GENERATED_LINE = re.compile(
    r"^[ \t]*(?:visual[ _]analysis|analysis|interpretation|summary|description)[ \t]*:",
    re.IGNORECASE,
)
_IMAGE_PATH = re.compile(
    r"(?:[A-Za-z]:[\\/]|/|\.{1,2}[\\/]|[\w.-]+[\\/])"
    r"[^\s<>\"'`]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif|svg)"
    r"(?=$|[\s\"'`,.;!?\)\]])",
    re.IGNORECASE,
)


def _entity_key(value: str) -> str:
    return " ".join(value.casefold().split())


def _normalise(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _neutral_description(description: str) -> tuple[str, str]:
    """Return neutral text plus the removed prose used to check copied edges."""
    if not description.strip() or description.startswith(_OMITTED_DESCRIPTION):
        return description, ""

    source_lines = []
    generated_lines = []
    raw_source = False
    html_table = False
    for line in description.splitlines():
        if _GENERATED_LINE.match(line):
            raw_source = False
            html_table = False
            generated_lines.append(line)
        elif _SOURCE_LINE.match(line):
            source_lines.append(line)
            raw_source = bool(_RAW_SOURCE_LINE.match(line))
            html_table = "<table" in line.casefold() and "</table>" not in line.casefold()
            if "</table>" in line.casefold():
                raw_source = False
        elif raw_source:
            source_lines.append(line)
            if html_table and "</table>" in line.casefold():
                raw_source = False
                html_table = False
        else:
            generated_lines.append(line)
    # Some summaries embed an asset path in prose instead of a separate field.
    # Keep those paths discoverable after removing the surrounding interpretation.
    retained_sources = "\n".join(source_lines)
    for path in _IMAGE_PATH.findall(description):
        if path not in retained_sources:
            source_lines.append(f"Image Path: {path}")
            retained_sources += "\n" + path
    neutral = "\n".join([_OMITTED_DESCRIPTION, *source_lines])
    return neutral, "\n".join(generated_lines)


def _copied_modal_clause(clause: str, descriptions: list[str]) -> bool:
    candidate = _normalise(clause)
    if not candidate:
        return False
    for description in descriptions:
        original = _normalise(description)
        if candidate == original:
            return True
        # Whole copied sentences are strong evidence; keyword overlap alone is
        # insufficient because a real text fact may discuss the same figure.
        for sentence in re.split(r"(?<=[.!?])\s+|\n+|<SEP>", description):
            copied = _normalise(sentence)
            if len(copied) >= 30 and len(copied.split()) >= 6:
                if copied in candidate or candidate in copied:
                    if len(candidate) >= 30 and len(candidate.split()) >= 6:
                        return True
    return False


def _load_item(line: str) -> dict[str, Any] | None:
    try:
        item = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return None
    return item if isinstance(item, dict) else None


def sanitize_generated_modal_graph_descriptions(prompt: str) -> tuple[str, int]:
    """Neutralize generated descriptions of explicitly typed modal graph nodes.

    Returns the prompt and number of changed JSON rows. Only exact modal types
    are recognized, never names containing words such as "image" or "table".
    Relationship clauses are removed only when an endpoint is a sanitized modal
    node and the clause repeats its generated prose. Other clauses, metadata,
    raw source fields, and all content outside graph blocks are preserved.
    The caller controls whether generated-analysis stripping is enabled.
    """
    if not prompt:
        return prompt, 0
    blocks = list(_GRAPH_BLOCK.finditer(prompt))
    modal_descriptions: dict[str, list[str]] = {}
    changed_rows: dict[tuple[int, int], dict[str, Any]] = {}

    # Read all entities first: relationships may precede their entity block.
    for block_idx, block in enumerate(blocks):
        if block.group(2).casefold() != "entity":
            continue
        for line_idx, line in enumerate(block.group(3).splitlines(keepends=True)):
            item = _load_item(line)
            if item is None:
                continue
            entity_type = item.get("type", item.get("entity_type"))
            description = item.get("description")
            if not isinstance(entity_type, str) or entity_type.strip().casefold() not in _MODAL_TYPES:
                continue
            if not isinstance(description, str):
                continue
            neutral, generated = _neutral_description(description)
            if neutral == description:
                continue
            name = item.get("entity", item.get("entity_name"))
            if isinstance(name, str) and generated.strip():
                modal_descriptions.setdefault(_entity_key(name), []).append(generated)
            item["description"] = neutral
            changed_rows[(block_idx, line_idx)] = item

    for block_idx, block in enumerate(blocks):
        if block.group(2).casefold() != "relationship":
            continue
        for line_idx, line in enumerate(block.group(3).splitlines(keepends=True)):
            item = _load_item(line)
            if item is None or not isinstance(item.get("description"), str):
                continue
            descriptions = []
            for key in ("entity1", "entity2", "src_id", "tgt_id", "source", "target"):
                name = item.get(key)
                if isinstance(name, str):
                    descriptions.extend(modal_descriptions.get(_entity_key(name), []))
            if not descriptions:
                continue
            clauses = item["description"].split("<SEP>")
            retained = []
            removed = False
            for clause in clauses:
                sentences = re.split(r"(?<=[.!?])\s+", clause)
                kept = [s for s in sentences if not _copied_modal_clause(s, descriptions)]
                if len(kept) == len(sentences):
                    retained.append(clause)
                else:
                    removed = True
                    if kept:
                        retained.append(" ".join(kept))
            if not removed:
                continue
            item["description"] = "<SEP>".join(retained) if retained else _OMITTED_DESCRIPTION
            changed_rows[(block_idx, line_idx)] = item

    if not changed_rows:
        return prompt, 0
    parts = []
    end = 0
    for block_idx, block in enumerate(blocks):
        parts.append(prompt[end:block.start(3)])
        for line_idx, line in enumerate(block.group(3).splitlines(keepends=True)):
            replacement = changed_rows.get((block_idx, line_idx))
            if replacement is None:
                parts.append(line)
                continue
            newline = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            leading = line[:len(line) - len(line.lstrip(" \t"))]
            parts.append(leading + json.dumps(replacement, ensure_ascii=False) + newline)
        end = block.end(3)
    parts.append(prompt[end:])
    return "".join(parts), len(changed_rows)
