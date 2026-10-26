"""Deterministic structural graph candidate, not a semantic-equivalence claim."""
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from lightrag.operate import chunking_by_token_size
from lightrag.utils import compute_mdhash_id, make_relation_chunk_key
from lightrag.constants import GRAPH_FIELD_SEP
from raganything.telemetry import StageTelemetry


def text(value):
    return " ".join(map(str, value)) if isinstance(value, list) else str(value or "")


def split(tokenizer, content, size=300, overlap=15):
    if not content.strip():
        return []
    return chunking_by_token_size(tokenizer, content, chunk_token_size=size,
                                  chunk_overlap_token_size=overlap)



def graph_string(value):
    """Escape XML-illegal characters using a reversible literal encoding.

    Backslashes are doubled so an original literal backslash-u sequence remains
    distinct from an encoded control character. Legal XML whitespace and Unicode
    text stay intact. This function is never applied to raw JSON/chunk content.
    """
    result = []
    for char in str(value):
        point = ord(char)
        legal = (point in (0x9, 0xA, 0xD) or 0x20 <= point <= 0xD7FF
                 or 0xE000 <= point <= 0xFFFD or 0x10000 <= point <= 0x10FFFF)
        if char == "\\":
            result.append("\\\\")
        elif legal:
            result.append(char)
        else:
            result.append("\\u" + format(point, "04x"))
    return "".join(result)


def restore_graph_string(value):
    """Reverse graph_string without interpreting source escape sequences."""
    result, index = [], 0
    while index < len(value):
        if value[index] != "\\":
            result.append(value[index])
            index += 1
        elif value[index:index + 2] == "\\\\":
            result.append("\\")
            index += 2
        elif value[index:index + 2] == "\\u" and len(value[index:index + 6]) == 6:
            result.append(chr(int(value[index + 2:index + 6], 16)))
            index += 6
        else:
            raise ValueError("Unexpected structural graph escape")
    return "".join(result)


def plan_document(items, file_path, tokenizer):
    """Preserve source items; build only observable document/page/item relations."""
    if not items or any(not isinstance(i, dict) for i in items):
        raise ValueError("Expected a nonempty source content list")
    identity = file_path + "\0" + json.dumps(items, sort_keys=True, ensure_ascii=False)
    doc_id = compute_mdhash_id(identity, prefix="doc-")
    pages = defaultdict(list)
    for index, item in enumerate(items):
        page = item.get("page_idx", 0)
        if not isinstance(page, int) or isinstance(page, bool) or page < 0:
            raise ValueError("Invalid source page")
        pages[page].append((index, item))
    chunks, nodes, edges = {}, {}, []
    page_chunks, modal_records = {}, []
    page_names = {}
    now = int(time.time())

    def chunk(content, page, item_index=None, part=0, raw=None):
        order = len(chunks)
        cid = compute_mdhash_id(doc_id + "\0" + str(order) + "\0" + content, prefix="chunk-")
        row = dict(content=content, tokens=len(tokenizer.encode(content)),
                   chunk_order_index=order, full_doc_id=doc_id, file_path=file_path,
                   page_idx=page, llm_cache_list=[])
        if item_index is not None:
            row.update(is_multimodal=True, original_type=raw.get("type", "unknown"),
                       source_item_index=item_index, source_part_index=part, raw_item=deepcopy(raw))
        chunks[cid] = row
        return cid

    def node(name, kind, description, ids):
        name = graph_string(name)
        description = graph_string(description)
        nodes[name] = dict(entity_id=name, entity_type=kind, description=description,
                           source_id=GRAPH_FIELD_SEP.join(ids), file_path=graph_string(file_path), created_at=now)

    def edge(left, right, description, ids):
        left, right = graph_string(left), graph_string(right)
        description = graph_string(description)
        edges.append(dict(src_id=left, tgt_id=right, weight=1.0,
                          description=description, keywords="source, document, page, contains",
                          source_id=GRAPH_FIELD_SEP.join(ids), file_path=graph_string(file_path), created_at=now))

    doc_name = file_path + " | Source document"
    for page, entries in sorted(pages.items()):
        original_text = "\n\n".join(text(i.get("text")) for _, i in entries if i.get("type", "text") == "text")
        ids = []
        for piece in split(tokenizer, original_text):
            ids.append(chunk(piece["content"], page))
        page_name = file_path + " | Page " + str(page + 1)
        page_names[page] = page_name
        for index, item in entries:
            kind = item.get("type", "text")
            if kind == "text":
                continue
            image = item.get("img_path") or item.get("image_path")
            if kind == "image" and not image:
                raise ValueError("Structural image item requires its original asset path")
            if image and not Path(image).is_file():
                raise FileNotFoundError("Structural candidate requires resolved original image paths")
            caption = text(item.get(kind + "_caption", item.get("img_caption", [])))
            footnote = text(item.get(kind + "_footnote", item.get("img_footnote", [])))
            if kind == "table":
                body = caption + "\n" + text(item.get("table_body")) + "\n" + footnote
            elif kind == "equation":
                body = text(item.get("text")) + "\n" + text(item.get("latex")) + "\n" + text(item.get("text_format"))
            elif kind == "image":
                context = tokenizer.decode(tokenizer.encode(original_text)[:800])
                body = caption + "\n" + footnote + "\nOriginal same-page text:\n" + context
            else:
                body = json.dumps(item, sort_keys=True, ensure_ascii=False)
            header = "Original " + kind + " | " + file_path + " | page " + str(page + 1)
            if image:
                header += "\nImage Path: " + str(image)
            parts = split(tokenizer, body, size=900, overlap=15) or [dict(content="")]
            item_ids = []
            for part_index, piece in enumerate(parts):
                item_ids.append(chunk(header + "\n" + piece["content"], page, index, part_index, item))
            ids.extend(item_ids)
            label = caption.strip()[:160] or kind.title() + " item " + str(index + 1)
            name = page_name + " | " + label + " | item " + str(index + 1)
            description = header + "\n" + tokenizer.decode(tokenizer.encode(body)[:1200])
            node(name, kind, description, item_ids)
            edge(page_name, name, "Source item appears on this source page.", item_ids)
            modal_records.append(dict(item_index=index, page_idx=page, kind=kind,
                                      image_path=image, chunk_ids=item_ids))
        if not ids:
            ids.append(chunk("Source page " + str(page + 1) + " in " + file_path, page))
        page_chunks[page] = ids
        page_description = page_name + "\n" + original_text
        # Every original text block remains in its own indexed chunks; only the
        # repeated node embedding context is bounded.
        page_description = tokenizer.decode(tokenizer.encode(page_description)[:1200])
        node(page_name, "SourcePage", page_description, ids)
        edge(doc_name, page_name, "Source document contains this source page.", ids)
    all_ids = list(chunks)
    title = next((text(i.get("text")) for i in items if i.get("type") == "text" and i.get("text_level")), file_path)
    node(doc_name, "SourceDocument", file_path + "\n" + title, all_ids)
    ordered_pages = sorted(page_names)
    for left, right in zip(ordered_pages, ordered_pages[1:]):
        edge(page_names[left], page_names[right], "Next source page in document order.",
             page_chunks[left] + page_chunks[right])
    return dict(doc_id=doc_id, chunks=chunks, nodes=nodes, edges=edges,
                source_items=deepcopy(items), modal_items=modal_records)


async def insert_structural(rag, content_list, file_path, **_kwargs):
    lr = rag.lightrag
    telemetry = StageTelemetry(rag.logger, "index_structural")
    plan = plan_document(content_list, file_path, lr.tokenizer)
    doc = plan["doc_id"]
    now = int(time.time())
    iso = datetime.now(timezone.utc).isoformat()
    chunks, nodes, edges = plan["chunks"], plan["nodes"], plan["edges"]
    try:
        with telemetry.stage("structural_chunk_storage", chunk_count=len(chunks)):
            await lr.text_chunks.upsert(chunks)
            await lr.chunks_vdb.upsert(chunks)
        with telemetry.stage("structural_graph", nodes=len(nodes), edges=len(edges)):
            for name, row in nodes.items():
                await lr.chunk_entity_relation_graph.upsert_node(name, node_data=row)
            for row in edges:
                await lr.chunk_entity_relation_graph.upsert_edge(row["src_id"], row["tgt_id"],
                                                               edge_data={k: v for k, v in row.items() if k not in ("src_id", "tgt_id")})
            await lr.entities_vdb.upsert({
                compute_mdhash_id(name, prefix="ent-"): dict(row, entity_name=name, content=name + "\n" + row["description"])
                for name, row in nodes.items()})
            await lr.relationships_vdb.upsert({
                compute_mdhash_id(row["src_id"] + row["tgt_id"], prefix="rel-"):
                dict(row, content=row["keywords"] + "\t" + row["src_id"] + "\n" + row["tgt_id"] + "\n" + row["description"])
                for row in edges})
            await lr.entity_chunks.upsert({name: dict(chunk_ids=row["source_id"].split(GRAPH_FIELD_SEP),
                                                     count=len(row["source_id"].split(GRAPH_FIELD_SEP)), create_time=now, update_time=now)
                                           for name, row in nodes.items()})
            await lr.relation_chunks.upsert({make_relation_chunk_key(row["src_id"], row["tgt_id"]):
                dict(chunk_ids=row["source_id"].split(GRAPH_FIELD_SEP),
                     count=len(row["source_id"].split(GRAPH_FIELD_SEP)), create_time=now, update_time=now)
                for row in edges})
        with telemetry.stage("structural_document_commit"):
            raw = json.dumps(content_list, ensure_ascii=False)
            await lr.full_docs.upsert({doc: dict(content=raw, file_path=file_path)})
            await lr.full_entities.upsert({doc: dict(entity_names=list(nodes), count=len(nodes), update_time=now)})
            await lr.full_relations.upsert({doc: dict(relation_pairs=[[r["src_id"], r["tgt_id"]] for r in edges], count=len(edges), update_time=now)})
            await lr.doc_status.upsert({doc: dict(status="processed", chunks_count=len(chunks), chunks_list=list(chunks),
                content_summary=raw[:200], content_length=len(raw), file_path=file_path, created_at=iso, updated_at=iso,
                metadata=dict(mode="structural_graph", semantic_extraction=False))})
            await lr._insert_done()
            storage = Path(rag.config.working_dir)
            inventory = storage / "structural_source_inventory"
            inventory.mkdir(exist_ok=True)
            (inventory / (doc + ".json")).write_text(json.dumps(dict(source_items=content_list, modal_items=plan["modal_items"]), ensure_ascii=False))
    except BaseException:
        await lr.doc_status.upsert({doc: dict(status="failed", chunks_count=len(chunks), chunks_list=list(chunks),
            content_summary="Structural build incomplete", content_length=0, file_path=file_path,
            created_at=iso, updated_at=iso, error_msg="Structural build failed")})
        await lr.doc_status.index_done_callback()
        raise


def enable_structural_build(rag):
    async def insert(content_list, file_path="unknown_document", **kwargs):
        return await insert_structural(rag, content_list, file_path, **kwargs)
    rag.insert_content_list = insert
    return dict(schema=1, mode="structural_graph", generation_calls=0,
                graph_semantics="observable document/page/item/next-page topology only",
                semantic_graph_equivalence=False, requires_separate_accuracy_validation=True,
                chunk_identity="source_scoped", raw_items_preserved=True, graph_string_encoding="xml_controls_backslash_v1")
