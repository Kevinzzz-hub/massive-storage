"""Additive visual recall from graph evidence and the already-retrieved source gallery.

No guessed document anchor is used to exclude evidence. Original graph images
receive their own early slots before lexical recovery, whose captions can be
unrelated to the question despite keyword matches.
"""
import os
import re
from typing import Any

_PATH = re.compile(r'Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))', re.I)
_GALLERY = re.compile(r'\b(?:activities|actions|tasks|engaged|depict\w*|illustrations?|photographs?|photos?|pictures?|images?)\b', re.I)
_NUMBERED = re.compile(r'\b(?:fig(?:ure)?s?\.?|tables?|pages?)\s*\d', re.I)

def _path(row):
    path = row.get('resolved_image_path') or row.get('image_path') or ''
    return os.path.abspath(str(path).replace('\\', '/')) if path else ''

def _tokens(value):
    return set(re.findall(r'[a-z]{3,}', str(value).casefold()))

def expand_visual_candidates(query: str, prompt: str,
                             ranked: list[dict[str, Any]],
                             all_candidates: list[dict[str, Any]], *,
                             graph_limit: int = 4,
                             adjacent_limit: int = 3) -> list[dict[str, Any]]:
    """Retain ranked recovery; prepend indexed images from actual graph hits.

    For unnumbered activity/photo queries, supplement up to six image
    candidates from the same actual source, ordered by proximity and topic. A neighboring
    picture need not repeat the activity in its photographer-only caption.
    Graph paths alone never cause other documents to be deleted. Inputs are
    copied, never mutated. Image processing enforces the final payload limit.
    """
    graph_limit = max(0, min(8, int(graph_limit)))
    adjacent_limit = max(0, min(6, int(adjacent_limit)))
    lookup = {}
    for candidate in all_candidates:
        for field in ('resolved_image_path', 'image_path'):
            value = candidate.get(field)
            if value:
                lookup[os.path.abspath(str(value).replace('\\', '/'))] = candidate
    graph, seen = [], set()
    for match in _PATH.finditer(prompt):
        key = os.path.abspath(match.group(1).strip().replace('\\', '/'))
        if key not in lookup or len(graph) >= graph_limit:
            continue
        row = lookup[key]
        canonical = _path(row)
        if canonical in seen:
            continue
        seen.add(canonical)
        graph.append({**row, 'score': max(8.0, float(row.get('score', 0))),
                      'selection_reason': 'graph_retrieved_image'})
    supplements = []
    if graph and adjacent_limit and _GALLERY.search(query) and not _NUMBERED.search(query):
        topic = _tokens(query)
        options = []
        for position, row in enumerate(all_candidates):
            key = _path(row)
            page = row.get('page_idx')
            if not key or key in seen or row.get('content_type') != 'image' or not isinstance(page, int):
                continue
            peers = [g for g in graph if g.get('file_ref') == row.get('file_ref') and isinstance(g.get('page_idx'), int)]
            if not peers:
                continue
            distance = min(abs(g['page_idx']-page) for g in peers)
            overlap = len(topic & _tokens(str(row.get('caption', ''))+' '+str(row.get('nearby_text', ''))))
            forward = any(g['page_idx'] < page for g in peers)
            options.append(((distance, -overlap, -int(forward), position), row))
        for _, row in sorted(options, key=lambda item: item[0]):
            key = _path(row)
            if key in seen:
                continue
            seen.add(key)
            supplements.append({**row, 'score': 8.0, 'selection_reason': 'source_gallery_image'})
            if len(supplements) >= adjacent_limit:
                break
    result = graph + supplements
    for row in ranked:
        key = _path(row)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        result.append(dict(row))
    return result