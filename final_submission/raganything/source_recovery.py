"""Conservative source recovery from indexed original text and visual metadata.

No model, network, benchmark identifiers, or reference answers are involved. A
proper name or a rare query term plus another topic term can connect a missed
figure to its source. Recovery is additive and stays inside the image budget.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

from .evidence_selection import _references


_STOP = set("a an the and or of to in on for from with by at as is are was were be been it its this that these those what which how why when where does do did can could would should please describe explain compare comparison comparing difference differences between versus vs show shows shown showing illustrated image images figure figures fig figs table tables graph graphs chart charts plot plots panel panels diagram diagrams page pages source sources document documents paper papers report reports pdf pdfs value values number numbers data provided change changes changing percent percentage point points parameter parameters moving move associated main issue issue's February January March April May June July August September October November December".casefold().split())
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’-]{2,}")
_QUOTES = re.compile(r'''["“]([^"”\n]{3,160})["”]|(?<!\w)['‘]([^'’\n]{3,160})['’](?!\w)''')
_TITLES = re.compile(r"\b[A-Z][A-Za-z0-9'’-]*(?:(?:\s+(?:of|the|and|for|in|on|de|van))?\s+[A-Z][A-Za-z0-9'’-]*)+\b")
_PATH = re.compile(r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))", re.I)
_SOURCE = re.compile(r"(?:Raw text source|Source|Document|file_ref):\s*([^\s,\n]+\.pdf)", re.I)
_IDENTIFIER = re.compile(r"\b(?:ISSN|ISBN|DOI|serial\s+number|catalog(?:ue)?\s+number|publication\s+(?:date|year))\b", re.I)
_COVER = re.compile(r"\b(?:cover|front\s+page|title\s+page)\b", re.I)
_SETTING = re.compile(r"\b(?:setting|environment|surroundings?|scene|background)\b", re.I)


_SINGLE_NAME = re.compile(r"(?<![\w'’-])([A-Z][A-Za-z0-9]{3,})(?:['’]s)?(?![\w-])")
_CAMEL = re.compile(r"[a-z][A-Z]")
_CORPUS_CACHE: dict[tuple, str] = {}


def _single_names(query: str) -> list[str]:
    """Single-word proper names (``StarNet``) that multiword title matching ignores.

    A sentence-initial capital is not evidence of a name unless the word is
    camel-cased; short all-capital abbreviations and generic words are skipped.
    """
    found = []
    for match in _SINGLE_NAME.finditer(query):
        word = match.group(1)
        before = query[:match.start()].rstrip()
        starts_sentence = not before or before[-1] in ".?!:;"
        if word.casefold() in _STOP or (word.isupper() and len(word) <= 4):
            continue
        if starts_sentence and not _CAMEL.search(word):
            continue
        found.append(word)
    return list(dict.fromkeys(found))


def _corpus_text(source_pages: list, image_gallery: list) -> str:
    """Space-normalized parsed text of every page, caption and table (cached)."""
    key = (id(source_pages), len(source_pages), id(image_gallery), len(image_gallery))
    if key not in _CORPUS_CACHE:
        _CORPUS_CACHE.clear()
        parts = [_normalized(row.get("raw_text") or "") for row in source_pages]
        parts.extend(_normalized(_visual_text(row)) for row in image_gallery)
        _CORPUS_CACHE[key] = " " + " ".join(part for part in parts if part) + " "
    return _CORPUS_CACHE[key]


def _text_unresolved_names(query: str, source_pages: list, image_gallery: list) -> list[str]:
    """Names in the question that occur nowhere in the parsed text of the corpus.

    Such a name can only be answered from pixels (a logo, stamp, label inside a
    picture), so lexical and caption-based recovery cannot locate its visual.
    """
    names = _single_names(query)
    if not names:
        return []
    corpus = _corpus_text(source_pages, image_gallery)
    unresolved = []
    for name in names:
        joined = re.sub(r"[^a-z0-9]+", "", name.casefold())
        variants = {joined, _normalized(name)}
        variants |= {value + "s" for value in variants}
        if not any(f" {value} " in corpus for value in variants):
            unresolved.append(name)
    return unresolved


def _unlabelled(row: Mapping[str, Any]) -> bool:
    return not any(str(row.get(key) or "").strip() for key in ("caption", "footnote", "table_text"))


def _dense_unlabelled_focus(rows: list) -> list[float] | None:
    """Bounding region of the largest column/row cluster of small unlabelled visuals."""
    boxes = [box for box in (_bbox(row.get("bbox")) for row in rows)
             if box and (box[2] - box[0]) * (box[3] - box[1]) <= 30_000]
    best: list = []
    for axis in (0, 1):
        groups: list[list] = []
        for box in sorted(boxes, key=lambda value: value[axis]):
            if groups and box[axis] <= max(member[axis + 2] for member in groups[-1]):
                groups[-1].append(box)
            else:
                groups.append([box])
        top = max(groups, key=len, default=[])
        if len(top) > len(best):
            best = top
    if len(best) < 2:
        return None
    left, top_edge = min(b[0] for b in best), min(b[1] for b in best)
    right, bottom = max(b[2] for b in best), max(b[3] for b in best)
    region = [max(0.0, left - 15), max(0.0, top_edge - 15), min(1000.0, right + 15), min(1000.0, bottom + 15)]
    if (region[2] - region[0]) * (region[3] - region[1]) > 450_000:
        return None
    return [round(value, 2) for value in region]


def _unresolved_name_page_requests(unresolved, ranked_visual, ranked_text, gallery, pages,
                                   raw_page_text, page_text, page_support, graph_paths, limit):
    """Original-page requests for names that exist only inside images.

    The best jointly supported retrieved document is used (two when support is
    close). Its page with the most unlabelled visuals is requested in full, with
    a focused render of the densest cluster of small unlabelled visuals.
    """
    if not unresolved or limit <= 0:
        return []
    doc_score: dict[str, float] = defaultdict(float)
    for rows, weight in ((ranked_visual, 4.0), (ranked_text, 2.0)):
        for position, row in enumerate(rows):
            if _file(row):
                doc_score[_file(row)] += weight / (1 + position / 2)
    # Graph-retrieved images are weak, noisy evidence of the source document:
    # lexical text/visual support dominates and the graph bonus is capped.
    graph_bonus: dict[str, float] = defaultdict(float)
    for row in gallery:
        if _path(row) in graph_paths:
            graph_bonus[_file(row)] = min(2.0, graph_bonus[_file(row)] + 1.0)
    for file_ref, bonus in graph_bonus.items():
        doc_score[file_ref] += bonus
    ranked = sorted(doc_score.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return []
    files = [ranked[0][0]]
    if len(ranked) > 1 and ranked[1][1] >= 0.75 * ranked[0][1]:
        files.append(ranked[1][0])
    label = ", ".join(unresolved[:2])
    requests = []
    for file_ref in files[:limit]:
        by_page: dict[int, list] = defaultdict(list)
        for row in gallery:
            if _file(row) == file_ref and _page(row) is not None and _unlabelled(row):
                by_page[_page(row)].append(row)
        if not by_page:
            continue
        page_idx = max(by_page, key=lambda page: (len(by_page[page]), page_support[(file_ref, page)], -page))
        key = (file_ref, page_idx)
        source = pages.get(key) or {"file_ref": by_page[page_idx][0].get("file_ref", file_ref), "page_idx": page_idx}
        request = {**source, "file_ref": source.get("file_ref", file_ref), "page_idx": page_idx,
                   "score": max(8.0, _score(source)),
                   "raw_text": (raw_page_text.get(key) or page_text.get(key, ""))[:4000],
                   "selection_reason": "source_recovery_unresolved_name_page"}
        focus = _dense_unlabelled_focus(by_page[page_idx])
        if focus:
            request.update({"focus_bbox": focus, "focus_bbox_units": "normalized_1000",
                            "focus_name": f"unlabelled logos and graphics that may show {label}"})
        requests.append(request)
    return requests


def _split_name(value: Any) -> str:
    # OCR commonly joins a lowercase brand to a capitalized product name.
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(value))


# The same page and visual texts are normalised for every candidate name; the results are
# pure functions of the text, so they are cached (same output, far less repeated work).
@lru_cache(maxsize=65536)
def _normalized_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", _split_name(text).casefold()))


def _normalized(value: Any) -> str:
    return _normalized_text(str(value))


@lru_cache(maxsize=65536)
def _tokens_text(text: str) -> frozenset[str]:
    words = {word.casefold().strip("'’-\u2019") for word in _WORD.findall(_split_name(text))} - _STOP
    return frozenset(word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word for word in words)


def _tokens(value: Any) -> frozenset[str]:
    return _tokens_text(str(value))


def _file(row: Mapping[str, Any]) -> str:
    return str(row.get("file_ref", "")).replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _page(row: Mapping[str, Any]) -> int | None:
    value = row.get("page_idx")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _path(row: Mapping[str, Any]) -> str:
    value = str(row.get("resolved_image_path") or row.get("image_path") or "")
    value = value.replace("\\", "/")
    return value.casefold() if re.match(r"^[a-z]:/", value, re.I) else value


def _identity(row: Mapping[str, Any]) -> tuple:
    if path := _path(row):
        return ("path", path)
    return ("item", _file(row), _page(row), row.get("item_index"), row.get("caption", ""))


def _visual_text(row: Mapping[str, Any]) -> str:
    return " ".join(str(row.get(key) or "") for key in ("caption", "footnote", "nearby_text", "table_text", "raw_text"))


def _names(query: str) -> list[str]:
    phrases = [next(part for part in match.groups() if part) for match in _QUOTES.finditer(query)]
    phrases.extend(match.group() for match in _TITLES.finditer(query))
    # Single generic title words (including the opening question word) never
    # anchor a source. Quoted multiword names survive trailing punctuation.
    return list(dict.fromkeys(_normalized(value) for value in phrases
                              if len(_tokens(value)) >= 2))


def _contains(text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {_normalized(text)} "


def _score(row: Mapping[str, Any]) -> float:
    try:
        value = float(row.get("score", 0))
        return value if math.isfinite(value) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(part, bool) or not isinstance(part, (int, float))
           or not math.isfinite(part) for part in value):
        return None
    left, top, right, bottom = map(float, value)
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        return None
    return left, top, right, bottom


def _named_page_focus(
    source: Mapping[str, Any],
    names: set[str],
    visuals: list[dict[str, Any]],
) -> tuple[dict[str, Any], tuple | None]:
    """Locate a named panel while retaining metadata outside its photo crop.

    MinerU sometimes separates a cover's title and artwork while leaving its
    small identifier as an empty text block. Use the original title box and its
    closest horizontally aligned visual, then retain a band above and below
    both. Never use a large paragraph containing an incidental title as a panel.
    ``text_blocks`` can be supplied by the index; older indexes already retain
    the original content-list filename and need only one small local JSON read.
    """
    blocks = source.get("text_blocks")
    if not isinstance(blocks, list):
        content_file = source.get("content_file")
        if not content_file:
            content_file = next((row.get("content_file") for row in visuals if row.get("content_file")), None)
        if not content_file:
            return {}, None
        try:
            path = Path(str(content_file))
            expected_name = Path(_file(source)).stem + "_content_list.json"
            if path.name.casefold() != expected_name.casefold() or path.stat().st_size > 16 * 1024 * 1024:
                return {}, None
            blocks = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, TypeError):
            return {}, None
        if not isinstance(blocks, list):
            return {}, None
    labels = []
    for block in blocks:
        if not isinstance(block, dict) or _page(block) not in (None, _page(source)):
            continue
        text = str(block.get("text") or "").strip()
        box = _bbox(block.get("bbox"))
        matching = [name for name in names if _contains(text, name)]
        if not box or not matching:
            continue
        longest = max(matching, key=len)
        if len(_normalized(text).split()) > max(12, 2 * len(longest.split())):
            continue
        labels.append((len(longest.split()), -len(text), text, box))
    if not labels:
        return {}, None
    _, _, title, label = max(labels)
    left, top, right, bottom = label
    label_width, label_height = right - left, bottom - top
    nearby = []
    for row in visuals:
        box = _bbox(row.get("bbox"))
        if not box or _page(row) != _page(source):
            continue
        x0, y0, x1, y1 = box
        width = x1 - x0
        overlap = max(0, min(right, x1) - max(left, x0))
        gap = max(0, top - y1, y0 - bottom)
        if (label_width * .5 <= width <= label_width * 2.4
                and overlap >= .6 * min(width, label_width)
                and gap <= max(label_height * 2, label_width * .22)):
            nearby.append(((gap, -overlap, -(width * (y1-y0))), row, box))
    focus_row = None
    if nearby:
        _, focus_row, box = min(nearby, key=lambda item: item[0])
        left, top, right, bottom = min(left, box[0]), min(top, box[1]), max(right, box[2]), max(bottom, box[3])
    # Identifier lines and dates typically lie above a title; publisher/ISBN
    # markings often lie below the artwork. Context bands include both ends.
    width = right - left
    region = [max(0, left - .10 * width), max(0, top - .28 * width),
              min(1000, right + .10 * width), min(1000, bottom + .28 * width)]
    if (region[2] - region[0]) * (region[3] - region[1]) > 700_000:
        return {}, None
    return {"focus_bbox": [round(value, 2) for value in region],
            "focus_name": title, "focus_bbox_units": "normalized_1000"}, (_identity(focus_row) if focus_row else None)


def recover_source_visuals(
    query: str,
    prompt: str,
    ranked_visual: list[dict[str, Any]],
    ranked_text: list[dict[str, Any]],
    image_gallery: list[dict[str, Any]],
    source_pages: list[dict[str, Any]],
    *,
    max_images: int = 8,
    max_page_requests: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return bounded visual candidates and explicit original-PDF page requests.

    ``source_pages`` should include ``file_ref``, zero-based ``page_idx`` and
    ``raw_text``. Raw text candidates can also be passed here. Full-page requests
    have the same source fields and a ``selection_reason``; feed them to
    ``render_source_page_evidence(..., include_cover=False)`` before other page
    supplements. Identifier requests may also include ``focus_bbox`` (0..1000)
    and ``focus_name`` for a readable named-panel supplement. This function
    never renders or guesses PDF pages.

    Recovery needs an exact quoted/proper-name phrase, an explicit PDF name, or
    a corpus-rare topic word accompanied by another query topic word. A figure
    number, score, generic keyword, or generated summary alone cannot establish
    a source. Competing equally supported named sources retain original order.
    Original candidates are kept after up to four recovered visuals; at least
    half the available image slots remain available to the original ranking.
    Inputs are copied and never modified. Scores of promoted rows are at least
    8 so existing lexical-score gates do not discard intentionally recalled rows.
    """
    image_limit = max(0, min(8, int(max_images)))
    page_limit = max(0, min(2, int(max_page_requests)))
    if image_limit == 0:
        return [], []

    originals = []
    seen = set()
    for row in ranked_visual:
        key = _identity(row)
        if key not in seen:
            seen.add(key)
            originals.append(dict(row))

    # Prefer scored/original metadata to duplicate gallery records.
    gallery, seen = [], set()
    for row in [*ranked_visual, *image_gallery]:
        key = _identity(row)
        if key not in seen and _file(row) and _page(row) is not None:
            seen.add(key)
            gallery.append(row)
    pages: dict[tuple[str, int], dict[str, Any]] = {}
    page_parts: dict[tuple[str, int], list[str]] = defaultdict(list)
    for row in [*source_pages, *ranked_text]:
        file_ref, page_idx = _file(row), _page(row)
        if file_ref and page_idx is not None:
            key = (file_ref, page_idx)
            pages.setdefault(key, dict(row))
            value = str(row.get("raw_text") or row.get("nearby_text") or "")
            if value and value not in page_parts[key]:
                page_parts[key].append(value)
    raw_page_text = {key: " ".join(parts) for key, parts in page_parts.items()}
    for row in gallery:
        key = (_file(row), _page(row))
        pages.setdefault(key, {"file_ref": row["file_ref"], "page_idx": _page(row)})
        page_parts[key].append(_visual_text(row))
    if not pages:
        return originals[:image_limit], []

    topic = _tokens(query)
    names = _names(query)
    all_files = {key[0] for key in pages}
    explicit_files = {name.casefold() for name in re.findall(r"\b[\w.-]+\.pdf\b", query, re.I)}
    if explicit_files and not explicit_files & all_files:
        return originals[:image_limit], []
    corpus_terms: dict[str, set[str]] = defaultdict(set)
    page_terms = {}
    page_text = {}
    for key in pages:
        value = " ".join(page_parts[key])
        page_text[key] = value
        hits = _tokens(value) & topic
        page_terms[key] = hits
        for term in hits:
            corpus_terms[term].add(key[0])
    rare_limit = max(1, len(all_files) // 100)
    rare = {term for term, files in corpus_terms.items()
            if len(term) >= 6 and len(files) <= rare_limit}

    support: dict[str, float] = defaultdict(float)
    page_support: dict[tuple[str, int], float] = defaultdict(float)
    for rows, weight in ((ranked_visual, 4.0), (ranked_text, 2.0)):
        for position, row in enumerate(rows):
            key = (_file(row), _page(row))
            value = weight / (1 + position / 2)
            support[key[0]] = max(support[key[0]], value)
            page_support[key] = max(page_support[key], value)
    graph_paths = {match.group(1).strip().replace("\\", "/") for match in _PATH.finditer(prompt or "")}
    for row in gallery:
        if _path(row) in graph_paths:
            key = (_file(row), _page(row))
            support[key[0]] = max(support[key[0]], 5.0)
            page_support[key] = max(page_support[key], 5.0)
    for match in _SOURCE.finditer(prompt or ""):
        support[match.group(1).replace("\\", "/").rsplit("/", 1)[-1].casefold()] = max(
            support[match.group(1).replace("\\", "/").rsplit("/", 1)[-1].casefold()], 1.0)

    doc_terms: dict[str, set[str]] = defaultdict(set)
    named: dict[str, set[str]] = defaultdict(set)
    for key, hits in page_terms.items():
        doc_terms[key[0]].update(hits)
        named[key[0]].update(name for name in names if _contains(page_text[key], name))
    anchors = []
    for file_ref, hits in doc_terms.items():
        if explicit_files and file_ref not in explicit_files:
            continue
        has_name = bool(named[file_ref])
        has_rare_topic = len(hits) >= 2 and bool(hits & rare)
        if not (has_name or has_rare_topic or file_ref in explicit_files):
            continue
        # Names are stronger than lexical topics; retrieved source support breaks
        # ties between publisher listings that repeat exactly the same title.
        strength = (int(file_ref in explicit_files), int(has_name),
                    max((len(name.split()) for name in named[file_ref]), default=0),
                    support[file_ref], len(hits & rare), len(hits))
        anchors.append((strength, file_ref))
    anchors.sort(reverse=True)
    pixel_pages = _unresolved_name_page_requests(
        _text_unresolved_names(query, source_pages, image_gallery) if page_limit else [],
        ranked_visual, ranked_text, gallery, pages, raw_page_text, page_text,
        page_support, graph_paths, page_limit)
    if not anchors:
        return originals[:image_limit], pixel_pages[:page_limit]
    if (len(anchors) > 1 and anchors[0][0] == anchors[1][0]
            and not explicit_files):
        return originals[:image_limit], pixel_pages[:page_limit]
    # Use the strongest supported source, plus separately explicit documents for
    # comparisons. This changes ordering, never deletes other source evidence.
    anchor_files = [anchors[0][1]] if not explicit_files else [file_ref for _, file_ref in anchors[:2]]
    recovered_options = []
    page_options = []
    query_refs = set(_references(query))
    for file_ref in anchor_files:
        source_keys = [key for key in pages if key[0] == file_ref]
        anchor_pages = sorted(source_keys, key=lambda key: (
            sum(_contains(page_text[key], name) for name in named[file_ref]),
            len(page_terms[key] & rare), len(page_terms[key]), page_support[key], -key[1]), reverse=True)
        best_page = anchor_pages[0]
        for position, row in enumerate(gallery):
            if _file(row) != file_ref or not _path(row):
                continue
            key = (file_ref, _page(row))
            local = _visual_text(row)
            core = " ".join(str(row.get(field) or "") for field in ("caption", "footnote", "table_text"))
            name_hits = sum(_contains(local, name) for name in named[file_ref])
            core_hits = _tokens(core) & topic
            local_hits = _tokens(local) & topic
            distance = min(abs(key[1] - value[1]) for value in anchor_pages[:2])
            references = set(_references(core))
            query_reference = bool(query_refs & references)
            # Source-page references only apply locally. An unrelated Figure 3
            # in another source is never a match, nor are equations treated as
            # figures. Nearby raw text provides references for caption-poor rows.
            text_reference = bool(references & set(_references(raw_page_text.get(key, ""))))
            same_topic_page = len(page_terms[key]) >= 2 and bool(page_terms[key] & rare)
            if not (name_hits or query_reference or core_hits or (same_topic_page and distance <= 1)):
                continue
            # A broad page full of thumbnails is not a reason to recover every
            # image; a locally named thumbnail wins before page-only neighbors.
            reason = ("source_recovery_named_visual" if name_hits else
                      "source_recovery_query_reference" if query_reference else
                      "source_recovery_topic_figure" if core_hits else
                      "source_recovery_topic_page")
            priority = (name_hits, int(query_reference), len(core_hits & rare), len(core_hits),
                        int(text_reference), len(local_hits & rare), len(local_hits),
                        -distance, page_support[key], -position)
            recovered_options.append((priority, row, reason))
        # A bounded original page is useful when the named crop omits an
        # identifier/cover, or a tiny visual omits its requested surroundings.
        wants_page = bool(_IDENTIFIER.search(query) or _COVER.search(query)
                          or (named[file_ref] and _SETTING.search(query)))
        if wants_page and page_limit:
            named_visuals = [(priority, row, reason) for priority, row, reason in recovered_options
                             if _file(row) == file_ref and priority[0] > 0]
            named_visuals.sort(key=lambda item: item[0], reverse=True)
            selected_page = (file_ref, _page(named_visuals[0][1])) if named_visuals else best_page
            if (_COVER.search(query) and not named_visuals
                    and file_ref in explicit_files and (file_ref, 0) in pages):
                selected_page = (file_ref, 0)
            if named[file_ref] or file_ref in explicit_files:
                reason = ("source_recovery_identifier_page" if _IDENTIFIER.search(query) else
                          "source_recovery_setting_page" if _SETTING.search(query) else
                          "source_recovery_cover_page")
                source = pages[selected_page]
                request = {**source, "file_ref": source.get("file_ref", file_ref),
                           "page_idx": selected_page[1], "score": max(8.0, _score(source)),
                           "raw_text": (raw_page_text.get(selected_page) or page_text[selected_page])[:4000],
                           "selection_reason": reason}
                if _IDENTIFIER.search(query) and named[file_ref]:
                    page_visuals = [row for row in gallery if (_file(row), _page(row)) == selected_page]
                    focus, focused_identity = _named_page_focus(request, named[file_ref], page_visuals)
                    request.update(focus)
                    if focused_identity is not None:
                        recovered_options = [((priority[0] + 1, *priority[1:]), row, reason)
                                             if _identity(row) == focused_identity else (priority, row, reason)
                                             for priority, row, reason in recovered_options]
                page_options.append(request)

    recovered_options.sort(key=lambda item: item[0], reverse=True)
    # Recalled rows may promote an original row, which is then deduplicated.
    recovered, seen = [], set()
    recovery_limit = min(4, max(1, image_limit // 2))
    for _, row, reason in recovered_options:
        key = _identity(row)
        if key in seen:
            continue
        seen.add(key)
        recovered.append({**row, "score": max(8.0, _score(row)), "selection_reason": reason})
        if len(recovered) >= recovery_limit:
            break
    result = recovered
    for row in originals:
        if _identity(row) not in seen:
            result.append(dict(row))
            seen.add(_identity(row))
        if len(result) >= image_limit:
            break
    requested = {(_file(row), _page(row)) for row in page_options}
    page_options.extend(row for row in pixel_pages if (_file(row), _page(row)) not in requested)
    return result[:image_limit], page_options[:page_limit]
