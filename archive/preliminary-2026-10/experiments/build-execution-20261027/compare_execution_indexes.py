#!/usr/bin/env python3
"""Compare LightRAG persisted indexes entirely offline (stdlib + numpy only).

Exit 0 means equivalent, 1 means difference or invalid storage. Timestamps are
ignored only at documented schema paths; raw_item/source_items stay complete.
"""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zlib
import numpy as np

VECTOR_FILES = ("vdb_chunks.json", "vdb_entities.json", "vdb_relationships.json")
IGNORED_TIMESTAMP_PATHS = {
    "kv_store_*.json": ["$[record_id].create_time", "$[record_id].update_time"],
    "kv_store_doc_status.json": [
        "$[document_id].created_at", "$[document_id].updated_at",
        "$[document_id].metadata.processing_start_time",
        "$[document_id].metadata.processing_end_time"],
    "vdb_*.json": ["$.data[*].__created_at__"],
    "*.graphml": ["node/edge attribute created_at"],
    "structured_evidence_index_v1.json.gz": ["$.storage_signature.mtime_ns"],
}


def _unique_object(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"duplicate JSON key: {key!r}")
        output[key] = value
    return output


def read_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.name.endswith(".gz") else raw,
                      object_pairs_hook=_unique_object)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def difference_paths(a, b, path="$", limit=12):
    result = []
    if type(a) is not type(b):
        return [path + ":type"]
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if len(result) >= limit:
                break
            child = f"{path}[{key!r}]"
            result.extend([child + ":missing"] if key not in a or key not in b else
                          difference_paths(a[key], b[key], child, limit-len(result)))
    elif isinstance(a, list):
        if len(a) != len(b):
            result.append(path + ":length")
        for index, (left, right) in enumerate(zip(a, b)):
            if len(result) >= limit:
                break
            result.extend(difference_paths(left, right, f"{path}[{index}]", limit-len(result)))
    elif a != b:
        result.append(path)
    return result


def compare_mapping(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict):
        raise ValueError("expected mapping keyed by record ID")
    missing, extra = sorted(set(a)-set(b)), sorted(set(b)-set(a))
    changed = [{"id": k, "paths": difference_paths(a[k], b[k]),
                "reference_sha256": digest(a[k]), "candidate_sha256": digest(b[k])}
               for k in sorted(set(a)&set(b)) if canonical(a[k]) != canonical(b[k])]
    return {"passed": not (missing or extra or changed), "reference_count": len(a),
            "candidate_count": len(b), "missing_ids": missing, "extra_ids": extra,
            "changed_count": len(changed), "changed": changed}


def normalize_json(name, value):
    # Shallow, filename-specific removal prevents hiding timestamp-named fields
    # in original parser content, nested raw_item, and source_items.
    if name.startswith("kv_store_") and name.endswith(".json"):
        if not isinstance(value, dict):
            raise ValueError("KV store must be an object")
        output = {}
        for record_id, record in value.items():
            if not isinstance(record, dict):
                raise ValueError(f"KV record {record_id!r} must be an object")
            record = dict(record)
            fields = ("created_at", "updated_at") if name == "kv_store_doc_status.json" else ("create_time", "update_time")
            for field in fields:
                record.pop(field, None)
            if name == "kv_store_doc_status.json" and isinstance(record.get("metadata"), dict):
                record["metadata"] = {k: v for k, v in record["metadata"].items()
                                      if k not in {"processing_start_time", "processing_end_time"}}
            output[record_id] = record
        return output
    if name == "structured_evidence_index_v1.json.gz" and isinstance(value, dict):
        value = dict(value)
        if isinstance(value.get("storage_signature"), dict):
            value["storage_signature"] = {k: v for k, v in value["storage_signature"].items() if k != "mtime_ns"}
    return value


def decode_vectors(value):
    """nano_vectordb matrix=float32/base64; LightRAG row=float16/zlib/base64."""
    dim, rows = value.get("embedding_dim"), value.get("data")
    if type(dim) is not int or dim <= 0 or not isinstance(rows, list):
        raise ValueError("invalid embedding_dim or data rows")
    raw = base64.b64decode(value["matrix"], validate=True)
    if len(raw) != len(rows)*dim*4:
        raise ValueError("matrix bytes do not match data count and embedding_dim")
    matrix = np.frombuffer(raw, dtype=np.float32).reshape(len(rows), dim)
    metadata, matrix_by_id, row_by_id, encoded_by_id = {}, {}, {}, {}
    for index, row in enumerate(rows):
        record_id = row.get("__id__")
        if not isinstance(record_id, str) or record_id in metadata:
            raise ValueError(f"missing, invalid, or duplicate vector ID: {record_id!r}")
        row_raw = zlib.decompress(base64.b64decode(row["vector"], validate=True))
        if len(row_raw) != dim*2:
            raise ValueError(f"row vector dimension mismatch: {record_id}")
        row_vector = np.frombuffer(row_raw, dtype=np.float16)
        if not np.isfinite(matrix[index]).all() or not np.isfinite(row_vector).all():
            raise ValueError(f"nonfinite vector: {record_id}")
        metadata[record_id] = {k: v for k, v in row.items() if k not in {"vector", "__created_at__"}}
        matrix_by_id[record_id], row_by_id[record_id] = matrix[index], row_vector
        encoded_by_id[record_id] = row["vector"]
    return metadata, matrix_by_id, row_by_id, encoded_by_id


def compare_vector_rows(a, b, atol, rtol):
    ids = sorted(set(a)&set(b))
    exact_rows = exact_components = components = 0
    bad_ids, worst_id = [], None
    max_abs = max_rel = cosine_sum = 0.0
    min_cosine = 1.0
    for record_id in ids:
        left, right = a[record_id], b[record_id]
        if left.shape != right.shape:
            bad_ids.append(record_id)
            continue
        exact_rows += left.tobytes() == right.tobytes()
        uint = np.uint16 if left.dtype == np.float16 else np.uint32
        exact_components += int(np.count_nonzero(left.view(uint) == right.view(uint)))
        components += left.size
        left, right = left.astype(np.float64), right.astype(np.float64)
        delta = np.abs(left-right)
        row_max = float(delta.max(initial=0.0))
        if row_max > max_abs:
            max_abs, worst_id = row_max, record_id
        relative = delta / np.maximum(np.abs(left), np.finfo(np.float64).tiny)
        max_rel = max(max_rel, float(relative.max(initial=0.0)))
        if not np.all(np.isclose(right, left, atol=atol, rtol=rtol, equal_nan=False)):
            bad_ids.append(record_id)
        denom = float(np.linalg.norm(left)*np.linalg.norm(right))
        cosine = float(np.dot(left, right)/denom) if denom else (1.0 if np.array_equal(left, right) else 0.0)
        cosine = min(1.0, max(-1.0, cosine))
        min_cosine, cosine_sum = min(min_cosine, cosine), cosine_sum+cosine
    missing, extra = sorted(set(a)-set(b)), sorted(set(b)-set(a))
    total_ids = len(set(a)|set(b))
    return {"passed": not (missing or extra or bad_ids), "compared_vectors": len(ids),
            "reference_vectors": len(a), "candidate_vectors": len(b), "total_vector_ids": total_ids,
            "missing_ids": missing, "extra_ids": extra, "different_vector_ids": bad_ids,
            "strict_byte_identical_vectors": exact_rows,
            "strict_byte_identical_rate": exact_rows/total_ids if total_ids else 1.0,
            "strict_component_byte_identical_rate": exact_components/components if components else 1.0,
            "max_abs_error": max_abs, "max_relative_error": max_rel, "worst_abs_error_id": worst_id,
            "min_cosine": min_cosine if ids else None, "mean_cosine": cosine_sum/len(ids) if ids else None}


def compare_nano(a, b, atol, rtol):
    am, ax, ar, ae = decode_vectors(a)
    bm, bx, br, be = decode_vectors(b)
    result = {"metadata": compare_mapping(am, bm),
              "storage_metadata": compare_mapping(
                  {k: v for k, v in a.items() if k not in {"data", "matrix"}},
                  {k: v for k, v in b.items() if k not in {"data", "matrix"}}),
              "matrix_float32": compare_vector_rows(ax, bx, atol, rtol),
              "row_vector_float16": compare_vector_rows(ar, br, atol, rtol)}
    common = set(ae)&set(be)
    result["row_encoded_byte_identical_rate"] = sum(ae[k] == be[k] for k in common)/len(common) if common else 1.0
    result["passed"] = all(result[k]["passed"] for k in ("metadata", "storage_metadata", "matrix_float32", "row_vector_float16"))
    return result


def convert_graph_value(text, kind):
    if kind in {"int", "long"}:
        return int(text)
    if kind in {"float", "double"}:
        return float(text)
    if kind == "boolean":
        if text not in {"true", "false", "0", "1"}:
            raise ValueError("invalid GraphML boolean")
        return text in {"true", "1"}
    return text or ""


def read_graphml(path):
    root = ET.parse(path).getroot()
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    keys, defaults = {}, {"node": {}, "edge": {}, "graph": {}}
    for key in root.findall("g:key", ns):
        target, name, kind = key.get("for", "all"), key.get("attr.name"), key.get("attr.type", "string")
        keys[key.attrib["id"]] = (name, kind)
        default = key.find("g:default", ns)
        if default is not None:
            for scope in defaults if target == "all" else (target,):
                defaults.setdefault(scope, {})[name] = convert_graph_value(default.text, kind)
    def attrs(element, scope):
        result = dict(defaults[scope])
        for item in element.findall("g:data", ns):
            name, kind = keys[item.attrib["key"]]
            result[name] = convert_graph_value(item.text, kind)
        if scope in {"node", "edge"}:
            result.pop("created_at", None)
        return result
    graphs = root.findall("g:graph", ns)
    if len(graphs) != 1:
        raise ValueError("expected exactly one GraphML graph")
    graph = graphs[0]
    nodes, edge_groups = {}, {}
    for node in graph.findall("g:node", ns):
        record_id = node.attrib["id"]
        if record_id in nodes:
            raise ValueError(f"duplicate graph node: {record_id}")
        nodes[record_id] = {"attributes": attrs(node, "node"),
                            "xml_attributes": {k: v for k, v in node.attrib.items() if k != "id"}}
    directed = graph.get("edgedefault", "undirected")
    for edge in graph.findall("g:edge", ns):
        a, b = edge.attrib["source"], edge.attrib["target"]
        edge_directed = edge.get("directed", "true" if directed == "directed" else "false")
        if edge_directed == "false":
            a, b = sorted((a, b))
        if a not in nodes or b not in nodes:
            raise ValueError("edge refers to absent node")
        identity = canonical([a, b, edge.get("id"), edge_directed])
        data = {"attributes": attrs(edge, "edge"), "xml_attributes": {k: v for k, v in edge.attrib.items()
                if k not in {"source", "target", "id", "directed"}}}
        edge_groups.setdefault(identity, []).append(data)
    edges = {identity: sorted(rows, key=canonical) for identity, rows in edge_groups.items()}
    return {"nodes": nodes, "edges": edges,
            "graph": {"xml_attributes": dict(graph.attrib), "attributes": attrs(graph, "graph")}}


def compare_indexes(reference, candidate, atol=1e-6, rtol=1e-5):
    reference, candidate = Path(reference), Path(candidate)
    if not reference.is_dir() or not candidate.is_dir():
        raise ValueError("--reference and --candidate must be storage directories")
    af = {p.relative_to(reference).as_posix(): p for p in reference.rglob("*") if p.is_file()}
    bf = {p.relative_to(candidate).as_posix(): p for p in candidate.rglob("*") if p.is_file()}
    missing, extra = sorted(set(af)-set(bf)), sorted(set(bf)-set(af))
    absent = {"reference": [n for n in VECTOR_FILES if n not in af],
              "candidate": [n for n in VECTOR_FILES if n not in bf]}
    report = {"reference": str(reference.resolve()), "candidate": str(candidate.resolve()),
              "atol": atol, "rtol": rtol, "ignored_timestamp_paths": IGNORED_TIMESTAMP_PATHS,
              "missing_files": missing, "extra_files": extra, "absent_required_vector_files": absent, "files": {}}
    strict_count = 0
    for name in sorted(set(af)&set(bf)):
        a, b = af[name], bf[name]
        strict = a.read_bytes() == b.read_bytes()
        strict_count += strict
        try:
            if a.name in VECTOR_FILES:
                result = {"kind": "nanovectordb", **compare_nano(read_json(a), read_json(b), atol, rtol)}
            elif a.name.endswith(".graphml"):
                left, right = read_graphml(a), read_graphml(b)
                result = {"kind": "graphml", **{k: compare_mapping(left[k], right[k]) for k in left}}
                result["passed"] = all(result[k]["passed"] for k in left)
            elif a.name.endswith((".json", ".json.gz")):
                left, right = normalize_json(a.name, read_json(a)), normalize_json(b.name, read_json(b))
                result = {"kind": "json", **compare_mapping(left, right)} if isinstance(left, dict) and isinstance(right, dict) else {
                    "kind": "json", "passed": canonical(left) == canonical(right), "paths": difference_paths(left, right)}
            else:
                result = {"kind": "bytes", "passed": strict}
            result["strict_file_bytes_identical"] = strict
        except Exception as exc:
            result = {"passed": False, "error": f"{type(exc).__name__}: {exc}", "strict_file_bytes_identical": strict}
        report["files"][name] = result
    count = len(set(af)|set(bf))
    report["strict_file_bytes_identical_count"] = strict_count
    report["strict_file_bytes_identical_rate"] = strict_count/count if count else 1.0
    report["passed"] = bool(af) and not (missing or extra or any(absent.values())) and all(v["passed"] for v in report["files"].values())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args(argv)
    for storage in (args.reference, args.candidate):
        if args.output.resolve().is_relative_to(storage.resolve()):
            parser.error("--output must be outside both storage directories")
    if not np.isfinite(args.atol) or not np.isfinite(args.rtol) or args.atol < 0 or args.rtol < 0:
        parser.error("tolerances must be finite and nonnegative")
    try:
        report = compare_indexes(args.reference, args.candidate, args.atol, args.rtol)
    except Exception as exc:
        report = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    failed = [n for n, value in report.get("files", {}).items() if not value["passed"]]
    print(json.dumps({"passed": report["passed"], "failed_files": failed, "output": str(args.output)}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())


