"""Read-only source and saved-index audit. Never opens a provider connection."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

LAB = Path(__file__).resolve().parent
SEP = "<SEP>"
NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_path(value):
    path = Path(str(value))
    if path.exists():
        return path
    if str(path).startswith("/mnt/") and len(str(path)) > 7:
        tail = str(path)[5:]
        win = Path(tail[0] + ":/" + tail[2:])
        if win.exists():
            return win
    return path


def source_audit():
    manifest = read(LAB / "baseline_verification.json")
    base = LAB / "baseline_source"
    candidate = LAB / "candidate_source"
    errors, changed, unchanged, absent = [], [], [], []
    rows = []
    for item in manifest["files"]:
        relative = item["path"]
        original = base / relative
        if not original.is_file() or sha(original) != item["sha256"]:
            errors.append("baseline changed: " + relative)
        counterpart = candidate / relative
        if not counterpart.exists():
            absent.append(relative)
        elif sha(counterpart) != item["sha256"]:
            changed.append(relative)
        else:
            unchanged.append(relative)
        rows.append(dict(path=relative, baseline_sha256=sha(original) if original.is_file() else None,
                         candidate_sha256=sha(counterpart) if counterpart.is_file() else None))
    frozen = [p for p in unchanged if
              p.startswith("baseline/raganything/") or
              "server" in p.lower() or "cloud" in p.lower() or
              p.endswith("/.env.example")]
    sensitive_changes = [p for p in changed + absent if
                         p.startswith("baseline/raganything/") or
                         "server" in p.lower() or "cloud" in p.lower() or
                         p.endswith("/.env.example")]
    errors.extend("frozen source changed: " + p for p in sensitive_changes)
    baseline_paths = {x["path"] for x in manifest["files"]}
    additions = sorted(str(p.relative_to(candidate)).replace("\\", "/")
                       for p in candidate.rglob("*") if p.is_file()
                       and "__pycache__" not in p.parts and
                       str(p.relative_to(candidate)).replace("\\", "/") not in baseline_paths)
    return dict(success=not errors, errors=errors, baseline_commit=manifest["baseline_commit"],
                baseline_verified_files=len(rows),
                candidate_changed_original_files=changed, candidate_missing_original_files=absent,
                candidate_added_files=additions, unchanged_frozen_files=frozen,
                frozen_source_changes=sensitive_changes)


def vector_rows(storage, kind):
    return read(storage / ("vdb_" + kind + ".json"))["data"]


def graph_rows(path):
    root = ET.parse(path).getroot()
    names = {row.attrib["id"]: row.attrib.get("attr.name") for row in root.findall("g:key", NS)}
    graph = root.find("g:graph", NS)
    nodes, edges = {}, []
    for tag in graph:
        label = tag.tag.rsplit("}", 1)[-1]
        data = {names[row.attrib["key"]]: row.text or "" for row in tag}
        if label == "node":
            nodes[tag.attrib["id"]] = data
        elif label == "edge":
            edges.append((tag.attrib["source"], tag.attrib["target"], data))
    return nodes, edges


def relation_key(left, right):
    return SEP.join(sorted([left, right]))


def audit_run(directory):
    result = read(directory / "result.json")
    storage = directory / "storage"
    chunks = read(storage / "kv_store_text_chunks.json")
    chunk_ids = set(chunks)
    vectors = vector_rows(storage, "chunks")
    nodes, edges = graph_rows(storage / "graph_chunk_entity_relation.graphml")
    entity_map = read(storage / "kv_store_entity_chunks.json")
    relation_map = read(storage / "kv_store_relation_chunks.json")
    statuses = read(storage / "kv_store_doc_status.json")
    errors, warnings, inherited_issues = [], [], []
    modal_ids = {key for key, row in chunks.items() if row.get("is_multimodal")}
    v_ids = [r["__id__"] for r in vectors]
    if set(v_ids) != chunk_ids or len(v_ids) != len(chunk_ids):
        errors.append("chunk/vector IDs differ or duplicate")
    for row in vectors:
        if row.get("content") != chunks[row["__id__"]]["content"]:
            errors.append("chunk/vector content differs: " + row["__id__"])
    for name, node in nodes.items():
        ids = set(filter(None, node.get("source_id", "").split(SEP)))
        if not ids or not ids <= chunk_ids:
            errors.append("node missing source chunks: " + name)
        mapping = entity_map.get(name, {})
        m_ids = set(mapping.get("chunk_ids", []))
        if not m_ids <= chunk_ids:
            errors.append("node/entity_chunks contains missing chunks: " + name)
        if not ids <= m_ids:
            detail = dict(kind="missing_modal_entity_chunk_mapping", entity=name,
                          missing_chunk_ids=sorted(ids - m_ids))
            if result["arm"] in ("baseline", "grouped") and (ids - m_ids) <= modal_ids:
                inherited_issues.append(detail)
            else:
                errors.append("node/entity_chunks mismatch: " + name)
    for left, right, edge in edges:
        ids = set(filter(None, edge.get("source_id", "").split(SEP)))
        if left not in nodes or right not in nodes or not ids or not ids <= chunk_ids:
            errors.append("edge missing endpoints/source chunks: " + relation_key(left, right))
        mapping = relation_map.get(relation_key(left, right), {})
        m_ids = set(mapping.get("chunk_ids", []))
        if not m_ids <= chunk_ids:
            errors.append("edge/relation_chunks contains missing chunks: " + relation_key(left, right))
        if not ids <= m_ids:
            detail = dict(kind="missing_modal_relation_chunk_mapping", relation=relation_key(left, right),
                          missing_chunk_ids=sorted(ids - m_ids))
            if result["arm"] in ("baseline", "grouped") and (ids - m_ids) <= modal_ids:
                inherited_issues.append(detail)
            else:
                errors.append("edge/relation_chunks mismatch: " + relation_key(left, right))
    for name, mapping in entity_map.items():
        if name not in nodes or not set(mapping.get("chunk_ids", [])) <= chunk_ids:
            errors.append("entity map orphan: " + name)
    for key, mapping in relation_map.items():
        if not set(mapping.get("chunk_ids", [])) <= chunk_ids:
            errors.append("relation map source orphan: " + key)
    for doc, row in statuses.items():
        if row.get("status") != "processed":
            errors.append("document unprocessed: " + doc)
        if not set(row.get("chunks_list", [])) <= chunk_ids:
            errors.append("document status references missing chunks: " + doc)
    entity_vectors = vector_rows(storage, "entities")
    relation_vectors = vector_rows(storage, "relationships")
    if {r["entity_name"] for r in entity_vectors} != set(nodes):
        errors.append("graph/entity vector names differ")
    graph_relations = {relation_key(a, b) for a, b, _ in edges}
    if {relation_key(r["src_id"], r["tgt_id"]) for r in relation_vectors} != graph_relations:
        errors.append("graph/relation vector endpoint pairs differ")
    if len(statuses) != len(result["input_manifest"]):
        errors.append("input/document count differs")
    input_errors, total_images = [], 0
    for source in result["input_manifest"]:
        for key in ("original", "prepared"):
            path = image_path(source[key])
            if not path.is_file() or sha(path) != source[key + "_sha256"]:
                input_errors.append("source file missing or modified: " + source["name"] + ":" + key)
        for image in source["images"]:
            path = image_path(image["path"])
            total_images += 1
            if not path.is_file() or sha(path) != image["sha256"]:
                input_errors.append("source image missing or modified: " + str(path))
    errors.extend(input_errors)
    structural = None
    if result["arm"] == "structural":
        inventory_files = sorted((storage / "structural_source_inventory").glob("*.json"))
        by_file = {}
        for path in inventory_files:
            doc_id = path.stem
            file_path = statuses.get(doc_id, {}).get("file_path")
            by_file[file_path] = (doc_id, read(path))
        modal_total, registered_total, image_headers = 0, 0, []
        for source in result["input_manifest"]:
            expected = read(image_path(source["prepared"]))
            file_name = source["name"] + ".pdf"
            if file_name not in by_file:
                errors.append("missing structural inventory: " + file_name)
                continue
            doc, inventory = by_file[file_name]
            if inventory["source_items"] != expected:
                errors.append("raw structural inventory differs: " + file_name)
            expected_modal = {i: value for i, value in enumerate(expected) if value.get("type", "text") != "text"}
            actual_modal = {r["item_index"]: r for r in inventory["modal_items"]}
            modal_total += len(expected_modal)
            registered_total += len(actual_modal)
            if set(actual_modal) != set(expected_modal):
                errors.append("source/modal inventory differs: " + file_name)
            for index, item in expected_modal.items():
                record = actual_modal.get(index, {})
                item_chunks = record.get("chunk_ids", [])
                if not item_chunks or not set(item_chunks) <= chunk_ids:
                    errors.append("modal inventory missing chunks: " + file_name + ":" + str(index))
                for cid in item_chunks:
                    row = chunks.get(cid, {})
                    if row.get("raw_item") != item or row.get("source_item_index") != index or row.get("full_doc_id") != doc:
                        errors.append("modal raw/source mapping differs: " + cid)
                    image = item.get("img_path") or item.get("image_path")
                    if image and "Image Path: " + image not in row.get("content", ""):
                        image_headers.append(cid)
        if len(inventory_files) != len(result["input_manifest"]):
            errors.append("structural inventory file count differs")
        if image_headers:
            warnings.append("Frozen query cannot inject images from legacy Image: header; experimental run superseded after fix")
        structural = dict(raw_modal_items=modal_total, registered_modal_items=registered_total,
                          inventory_documents=len(inventory_files), incompatible_image_header_chunks=image_headers,
                          semantic_equivalence=False, requires_answer_validation=True)
    incompatible_headers = bool(structural and structural["incompatible_image_header_chunks"])
    return dict(success=not errors, candidate_gate=(not errors and not incompatible_headers),
                recommendation=("do_not_use" if incompatible_headers else "pending_answer_accuracy"),
                name=directory.name, arm=result["arm"],
                wall_seconds=result["wall_seconds"], errors=errors, warnings=warnings,
                inherited_issues=inherited_issues,
                inherited_issue_counts={kind: sum(r["kind"] == kind for r in inherited_issues)
                                        for kind in sorted({r["kind"] for r in inherited_issues})},
                documents=len(statuses), chunks=len(chunks), chunk_vectors=len(vectors),
                nodes=len(nodes), edges=len(edges), source_images_checked=total_images,
                all_source_files_and_images_unchanged=not input_errors,
                structural=structural, _chunks=chunks, _manifest=result["input_manifest"])



def input_signature(run):
    manifest = run.get("_manifest")
    if not manifest:
        return None
    return sorted((row["name"], row["original_sha256"], row["prepared_sha256"],
                   tuple(sorted(image["sha256"] for image in row["images"])))
                  for row in manifest)


def apply_supersession(runs):
    """Exclude known failed artifacts only after exact-input replacements pass."""
    by_name = {run["name"]: run for run in runs}
    requirements = {
        "structural_energy_cold1": ("structural_energy_fixed_cold1", "incompatible_image_header"),
        "structural_corpus100_cold1": ("structural_corpus100_cold2", "GraphML_ParseError"),
    }
    for run in runs:
        run["excluded_from_candidate_gate"] = False
        if run["name"] not in requirements or run.get("arm") != "structural":
            continue
        replacement_name, defect = requirements[run["name"]]
        if defect == "GraphML_ParseError":
            known_defect = run.get("audit_exception_type") == "ParseError"
        else:
            known_defect = bool((run.get("structural") or {}).get("incompatible_image_header_chunks"))
        if not known_defect:
            continue
        replacement = by_name.get(replacement_name)
        same_inputs = bool(replacement and input_signature(run) is not None
                           and input_signature(run) == input_signature(replacement))
        replacement_passes = bool(
            replacement and replacement.get("arm") == "structural"
            and replacement.get("success") is True
            and replacement.get("candidate_gate") is True
            and not replacement.get("errors")
            and not replacement.get("inherited_issues") and same_inputs)
        run["recommendation"] = "superseded_do_not_use"
        run["supersession"] = dict(
            known_defect=defect, required_replacement=replacement_name,
            replacement_present=replacement is not None,
            exact_input_match=same_inputs,
            replacement_integrity_passed=replacement_passes)
        run["excluded_from_candidate_gate"] = replacement_passes


def self_test_supersession():
    import copy
    manifest = [dict(name="doc", original_sha256="original", prepared_sha256="prepared",
                     images=[dict(sha256="image")])]
    bad = dict(name="structural_corpus100_cold1", arm="structural", success=False,
               candidate_gate=False, audit_exception_type="ParseError",
               errors=["audit failed: ParseError"], _manifest=manifest)
    good = dict(name="structural_corpus100_cold2", arm="structural", success=True,
                candidate_gate=True, errors=[], inherited_issues=[], _manifest=manifest)
    for mutate, expected in (
        (lambda pair: pair.pop(), False),
        (lambda pair: pair[1].update(success=False), False),
        (lambda pair: pair[1].update(candidate_gate=False), False),
        (lambda pair: pair[1].update(errors=["new defect"]), False),
        (lambda pair: pair[1].update(_manifest=[dict(name="other", original_sha256="x",
                                                   prepared_sha256="y", images=[])]), False),
        (lambda pair: None, True),
    ):
        pair = copy.deepcopy([bad, good])
        mutate(pair)
        apply_supersession(pair)
        assert pair[0]["excluded_from_candidate_gate"] is expected
        assert pair[0]["success"] is False
        assert pair[0]["errors"] == bad["errors"]
    pair = copy.deepcopy([bad, good])
    pair[0]["audit_exception_type"] = "ValueError"
    apply_supersession(pair)
    assert pair[0]["excluded_from_candidate_gate"] is False
    pair = copy.deepcopy([bad, good])
    pair[0].update(name="structural_energy_cold1",
                   structural=dict(incompatible_image_header_chunks=["image-chunk"]))
    pair[1]["name"] = "structural_energy_fixed_cold1"
    apply_supersession(pair)
    assert pair[0]["excluded_from_candidate_gate"] is True
    print("SUPERSESSION_SELF_TEST_PASS 8 cases")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=LAB / "artifact_audit.json")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test_supersession()
        return
    source = source_audit()
    runs = []
    skipped = []
    for directory in sorted((LAB / "benchmarks").iterdir()):
        if not directory.is_dir():
            continue
        result_path = directory / "result.json"
        if not result_path.exists():
            skipped.append(directory.name)
            continue
        result = read(result_path)
        if result.get("success"):
            try:
                runs.append(audit_run(directory))
            except Exception as exc:
                runs.append(dict(name=directory.name, arm=result.get("arm"), success=False,
                                 candidate_gate=False, recommendation="do_not_use",
                                 audit_exception_type=type(exc).__name__,
                                 errors=["audit failed: " + type(exc).__name__ + ": " + str(exc)],
                                 _manifest=result.get("input_manifest")))
    pairs = []
    for grouped in [r for r in runs if r.get("arm") == "grouped" and "_chunks" in r]:
        for baseline in [r for r in runs if r.get("arm") == "baseline" and "_chunks" in r]:
            if [m["prepared_sha256"] for m in grouped["_manifest"]] != [m["prepared_sha256"] for m in baseline["_manifest"]]:
                continue
            old = {key: row["content"] for key, row in baseline["_chunks"].items() if not row.get("is_multimodal")}
            new = {key: row["content"] for key, row in grouped["_chunks"].items() if not row.get("is_multimodal")}
            pairs.append(dict(baseline=baseline["name"], grouped=grouped["name"],
                              text_chunk_ids_and_content_equal=(old == new),
                              text_chunks=len(old), all_modal_descriptions_equal=None,
                              explanation="Generated modal descriptions and semantic graph may differ."))
    apply_supersession(runs)
    for run in runs:
        run.pop("_chunks", None)
        run.pop("_manifest", None)
    # Original multimodal insertion fails to maintain reverse maps. Retain
    # those issues explicitly; never count them as a new grouped regression.
    # Failed artifacts keep all errors. Only a passing exact-input replacement
    # can retire known historical structural defects from the active gate.
    active = [r for r in runs if not r["excluded_from_candidate_gate"]]
    relative_gate = (source["success"] and all(r.get("candidate_gate", False) for r in active)
                     and all(p["text_chunk_ids_and_content_equal"] for p in pairs))
    report = dict(success=source["success"] and all(r["success"] for r in runs) and all(p["text_chunk_ids_and_content_equal"] for p in pairs),
                  candidate_gate=relative_gate,
                  active_candidate_gate_runs=[r["name"] for r in active],
                  excluded_with_passing_replacement=[r["name"] for r in runs if r["excluded_from_candidate_gate"]],
                  inherited_issues_present=any(r.get("inherited_issues") for r in runs),
                  strict_all_items_pass=(relative_gate and not any(r.get("inherited_issues") for r in runs)
                                         and not any(r.get("recommendation") == "superseded_do_not_use" for r in runs)),
                  source=source, benchmark_runs=runs, grouped_text_comparisons=pairs,
                  incomplete_or_failed_runs_excluded=skipped,
                  model_api_calls=0, interpretation="Artifact integrity only; candidate_gate excludes known historical defects only after exact-input corrected artifacts pass integrity; inherited reverse-map defects remain explicit. It is not answer accuracy, semantic equivalence, or permission to submit.")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "source"}, ensure_ascii=False, indent=2))
    print("SOURCE", json.dumps({k: v for k, v in source.items() if k not in ("baseline_file_hashes", "unchanged_frozen_files")}, ensure_ascii=False))
    raise SystemExit(0 if report["candidate_gate"] else 1)


if __name__ == "__main__":
    main()
