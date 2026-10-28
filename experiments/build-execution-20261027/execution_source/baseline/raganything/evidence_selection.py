"""Conservative, opt-in source scoping and reference-aware visual selection.

This module does not retrieve answers or decide whether facts are absent. Callers
supply ranked evidence and decide when to enable the selector.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

_STOP = set("a an the and or of to in on for from with by at as is are was were be been it its this that these those what which how why when where does do did can could would should please describe explain compare comparison comparing difference differences between versus vs show shows shown showing illustrated image images figure figures fig figs table tables graph graphs chart charts plot plots panel panels diagram diagrams page pages source sources document documents paper papers report reports pdf pdfs value values number numbers data provided".split())
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
_REF = re.compile(r"\b(?P<kind>fig(?:ure)?s?\.?|tables?)\s*(?P<num>\d+(?:\.\d+)*[a-z]?)\b", re.I)
_MORE_REF = re.compile(r"\s*(?P<link>,|and\b|&|to\b|through\b|[-–])\s*(?:(?P<kind>fig(?:ure)?s?\.?|tables?)\s*)?(?P<num>\d+(?:\.\d+)*[a-z]?)\b", re.I)
_MULTI_SOURCE = re.compile(r"\b(?:both|two|multiple|different)\s+(?:pdfs?|documents?|papers?|reports?)\b|\bacross\s+(?:pdfs|documents|papers|reports)\b", re.I)


def _tokens(text: str) -> set[str]:
    return {x.casefold().strip("'-") for x in _WORD.findall(str(text))} - _STOP


def _file(candidate: dict[str, Any]) -> str:
    return str(candidate.get("file_ref", "")).replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _score(candidate: dict[str, Any]) -> float:
    try:
        return float(candidate.get("score", 0.0))
    except (ValueError, TypeError):
        return 0.0


def _visual_text(candidate: dict[str, Any]) -> str:
    return " ".join(str(candidate.get(k, "")) for k in ("caption", "nearby_text", "table_text"))


def _identity(candidate: dict[str, Any]) -> tuple:
    path = candidate.get("resolved_image_path") or candidate.get("image_path")
    if path:
        normalized = str(path).replace("\\", "/")
        if re.match(r"^[A-Za-z]:/", normalized):
            return ("path", normalized.casefold())
        return ("path", str(Path(normalized).resolve(strict=False)))
    fields = (_file(candidate), candidate.get("page_idx"), candidate.get("content_type"), str(candidate.get("caption", "")))
    return ("metadata", *fields) if any(x is not None and x != "" for x in fields) else ("object", id(candidate))


def _reference_number(number: str) -> str:
    return re.sub(r"\d+", lambda match: str(int(match.group())), number.casefold())


def _references(text: str) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for match in _REF.finditer(str(text)):
        kind = "figure" if match.group("kind").casefold().startswith("fig") else "table"
        previous = _reference_number(match.group("num"))
        result.append((kind, previous))
        cursor = match.end()
        while extra := _MORE_REF.match(str(text), cursor):
            number = _reference_number(extra.group("num"))
            explicit_kind = extra.group("kind")
            next_kind = ("figure" if explicit_kind.casefold().startswith("fig") else "table") if explicit_kind else kind
            same_kind = next_kind == kind
            kind = next_kind
            if same_kind and extra.group("link").casefold() in ("-", "–", "to", "through") and previous.isdigit() and number.isdigit():
                start, end = int(previous), int(number)
                if 0 < end - start <= 10:
                    result.extend((kind, str(value)) for value in range(start + 1, end + 1))
                else:
                    result.append((kind, number))
            else:
                result.append((kind, number))
            previous, cursor = number, extra.end()
    return list(dict.fromkeys(result))


def select_scoped_visual_candidates(
    query: str,
    ranked_visual: list[dict[str, Any]],
    ranked_text: list[dict[str, Any]],
    all_visual_candidates: list[dict[str, Any]],
    *,
    top_k: int = 4,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Select source-consistent visuals only when source identity is supported.

    Uncertain and explicitly multi-document queries retain the original ranking.
    References from the top two same-source relevant text excerpts can recover
    figures omitted from the ranked pool. Bare figure numbers never anchor a file.
    Inputs are never modified. Unranked reference additions have score 0.0; callers
    should not subsequently discard them with a lexical-score threshold.
    """
    if top_k <= 0 or not ranked_visual:
        return [], "", False

    def collect(rows, reason):
        chosen, seen = [], set()
        for candidate in rows:
            key = _identity(candidate)
            if key in seen:
                continue
            seen.add(key)
            chosen.append({**candidate, "selection_reason": reason})
            if len(chosen) == top_k:
                break
        return chosen

    all_rows = list(ranked_visual) + list(all_visual_candidates)
    known_files = {_file(c) for c in all_rows if _file(c)}
    explicit = {
        name for name in known_files
        if re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w.-])", query, re.I)
    }
    # Detect unindexed filenames as well: a comparison must not accidentally be
    # scoped to only the document that happens to have indexed visual candidates.
    mentioned_pdfs = set(re.findall(r"\b[\w.-]+\.pdf\b", query, re.I))
    if len({name.casefold() for name in mentioned_pdfs}) > 1 or len(explicit) > 1 or _MULTI_SOURCE.search(query):
        return collect(ranked_visual, "original_rank_multi_source"), "", False

    if mentioned_pdfs and not explicit:
        return collect(ranked_visual, "original_rank_unknown_document"), "", False

    anchor = next(iter(explicit)) if len(explicit) == 1 else ""
    topic = _tokens(query)
    first = ranked_visual[0]
    first_file = _file(first)
    if not anchor and len(topic) >= 2 and first_file:
        visual_overlap = topic & _tokens(_visual_text(first))
        raw_first = ranked_text[0] if ranked_text else None
        if (raw_first and _file(raw_first) == first_file
                and len(visual_overlap & _tokens(raw_first.get("raw_text", ""))) >= 2
                and _score(first) > 0 and _score(raw_first) > 0):
            anchor = first_file
        else:
            others = [_score(c) for c in ranked_visual if _file(c) != first_file]
            if others and len(visual_overlap) >= 2 and _score(first) >= 8.0 and _score(first) >= 1.7 * max(others):
                anchor = first_file

    if not anchor and len(topic) >= 3:
        # Exact caption topic, excluding generic figure words and numbers. Do
        # not anchor on the presence of just one common caption keyword.
        matches = []
        for position, candidate in enumerate(ranked_visual):
            caption_topic = _tokens(candidate.get("caption", ""))
            if _file(candidate) and len(caption_topic) >= 3 and caption_topic <= topic:
                matches.append((len(caption_topic), -position, _file(candidate)))
        if matches:
            best_size = max(m[0] for m in matches)
            best_files = {m[2] for m in matches if m[0] == best_size}
            if len(best_files) == 1:
                anchor = next(iter(best_files))

    scoped = [c for c in ranked_visual if _file(c) == anchor] if anchor else []
    if not scoped:
        return collect(ranked_visual, "original_rank_uncertain_source"), "", False

    chosen, seen = [], set()

    def add(candidate, reason):
        key = _identity(candidate)
        if key in seen or len(chosen) >= top_k:
            return
        seen.add(key)
        row = {**candidate, "selection_reason": reason}
        row.setdefault("score", 0.0)
        chosen.append(row)

    add(scoped[0], "source_topic_anchor")
    query_refs = _references(query)
    text_refs = []
    for candidate in [c for c in ranked_text if _file(c) == anchor][:2]:
        text_refs.extend(_references(candidate.get("raw_text", "")))
    # Original scored candidates take precedence over duplicate unranked index
    # records. All-index candidates are considered only for explicit references.
    pool = scoped + [c for c in all_visual_candidates if _file(c) == anchor]
    for references, reason in ((query_refs, "query_reference"), (text_refs, "text_reference")):
        for reference in dict.fromkeys(references):
            for candidate in pool:
                if reference in _references(candidate.get("caption", "")):
                    add(candidate, reason)
    for candidate in scoped:
        add(candidate, "source_original_rank")
    return chosen, str(scoped[0].get("file_ref", "")), True