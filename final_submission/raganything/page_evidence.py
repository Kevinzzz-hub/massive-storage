"""Optional, bounded page images from original PDFs already selected by retrieval.

This module does not search the corpus or call a model. It only adds evidence;
callers must retain cropped images before these full-page supplements.
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
import uuid

from PIL import Image


_PAGE_CACHE_VERSION = 2
_VISUAL_QUERY = re.compile(
    r"\b(?:images?|illustrations?|depict\w*|pictures?|photographs?|photos?|"
    r"icons?|symbols?|drawings?|logos?)\b", re.IGNORECASE
)
_EXPLICIT_COVER = re.compile(
    r"\b(?:cover|front\s+page|first\s+page|title\s+page)\b", re.IGNORECASE
)
_NUMBERED_VISUAL = re.compile(
    r"\b(?:fig(?:ure)?\.?|table|chart|diagram|page)\s*(?:no\.?\s*)?\d+",
    re.IGNORECASE,
)


def should_include_cover(query: str) -> bool:
    """Allow the selected document's cover for unnumbered visual questions.

    A numbered figure/table/page remains the retrieval target. An explicit
    request for the cover always takes precedence over that heuristic.
    """
    return bool(
        _EXPLICIT_COVER.search(query or "")
        or (_VISUAL_QUERY.search(query or "") and not _NUMBERED_VISUAL.search(query or ""))
    )


def _load_renderer():
    try:
        import fitz
        return fitz
    except ImportError:
        pass
    # Official environment: pypdfium2 (installed with mineru) instead of PyMuPDF.
    try:
        from raganything import pdf_render_compat
        return pdf_render_compat
    except ImportError:
        return None


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _source_name(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    # A retrieval reference is a filename, never a path or URL. Check both
    # separators even when this module runs on Linux.
    if "/" in value or "\\" in value or ":" in value or "\x00" in value:
        return None
    if value in (".", "..") or Path(value).suffix.lower() != ".pdf":
        return None
    return value


def _page_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def _resolve_source_pdf(file_ref: str, parser_root: Path, pdf_roots: tuple[Path, ...]) -> Path | None:
    stem = Path(file_ref).stem
    locations = [
        (parser_root / stem / "auto" / f"{stem}_origin.pdf", parser_root),
        (parser_root / stem / f"{stem}_origin.pdf", parser_root),
        (parser_root / f"{stem}_origin.pdf", parser_root),
        (parser_root / file_ref, parser_root),
    ]
    locations.extend((root / file_ref, root) for root in pdf_roots)
    for candidate, allowed_root in locations:
        resolved = candidate.resolve()
        if _within(resolved, allowed_root) and resolved.is_file():
            return resolved
    return None


def _usable_cached_image(path: Path, max_edge: int, max_pixels: int) -> bool:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if min(width, height) < 1 or max(width, height) > max_edge:
                return False
            if width * height > max_pixels:
                return False
            image.verify()
        return True
    except Exception:
        return False


def render_source_page_evidence(
    selected_sources: Iterable[Mapping[str, Any]],
    *,
    parser_output_dir: str | Path,
    cache_dir: str | Path,
    query: str = "",
    max_pages: int = 2,
    max_edge: int = 1800,
    max_pixels: int = 3_000_000,
    include_cover: bool | None = None,
    pdf_roots: Iterable[str | Path] = (),
    existing_pages: Iterable[tuple[str, int]] = (),
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Render selected zero-based PDF pages, optionally adding one cover page.

    Each source must contain ``file_ref`` (a PDF basename) and integer
    ``page_idx``. ``score`` and page text are optional. The first valid source
    anchors cover selection; covers of other documents are never added.
    ``existing_pages`` can suppress full pages whose cropped evidence suffices.

    Results use the structured-evidence image fields plus provenance. At most
    four pages are added. Output dimensions are capped at 4096 pixels per edge
    and eight million pixels, using an explicit rendering matrix before raster
    allocation. PDFs larger than 100 MiB, with over 2000 pages, encrypted PDFs,
    invalid indices, missing PyMuPDF, and rendering failures are skipped. These
    are supplemental images; callers must not replace or demote existing images.
    """
    log = logger or logging.getLogger(__name__)
    try:
        page_limit = max(0, min(4, int(max_pages)))
        edge_limit = min(4096, int(max_edge))
        pixel_limit = min(8_000_000, int(max_pixels))
        if not page_limit or edge_limit < 4 or pixel_limit < 16:
            return []
        parser_root = Path(parser_output_dir).resolve()
        cache_root = Path(cache_dir).resolve()
        roots = tuple(Path(root).resolve() for root in pdf_roots)
        renderer = _load_renderer()
        if renderer is None:
            log.debug("Source-page evidence unavailable: PyMuPDF is not installed")
            return []
        sources = []
        for item in selected_sources:
            file_ref = _source_name(item.get("file_ref"))
            page_idx = _page_number(item.get("page_idx"))
            if file_ref is not None and page_idx is not None:
                sources.append({**item, "file_ref": file_ref, "page_idx": page_idx})
        if not sources:
            return []
        expanded_sources = []
        for source in sources:
            bbox = source.get("focus_bbox")
            valid = (isinstance(bbox, (list, tuple)) and len(bbox) == 4
                     and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in bbox)
                     and 0 <= bbox[0] < bbox[2] <= 1000 and 0 <= bbox[1] < bbox[3] <= 1000)
            full = {k:v for k,v in source.items() if k not in ("focus_bbox","focus_name")}
            expanded_sources.append(full)
            if valid:
                expanded_sources.append({**source, "focus_bbox": list(bbox)})
        sources = expanded_sources
        omitted = set(existing_pages)
        cover_allowed = should_include_cover(query) if include_cover is None else bool(include_cover)
        first = sources[0]
        cover = {"file_ref": first["file_ref"], "page_idx": 0, "score": first.get("score", 0)}
        if cover_allowed:
            if _EXPLICIT_COVER.search(query or ""):
                sources.insert(0, cover)
            else:
                sources.insert(1, cover)
        cache_root.mkdir(parents=True, exist_ok=True)
    except Exception as error:
        log.debug("Source-page evidence setup skipped: %s", error)
        return []

    results: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for source in sources:
        if len(results) >= page_limit:
            break
        key = (source["file_ref"], source["page_idx"])
        focus = source.get("focus_bbox")
        identity = (*key, tuple(focus) if focus else None)
        if identity in seen or (key in omitted and not focus):
            continue
        seen.add(identity)
        temporary_path = None
        try:
            pdf_path = _resolve_source_pdf(key[0], parser_root, roots)
            if pdf_path is None:
                log.debug("No original PDF for selected source %s", key[0])
                continue
            stat = pdf_path.stat()
            if stat.st_size > 100 * 1024 * 1024:
                log.debug("Original PDF exceeds source-page size bound: %s", key[0])
                continue
            fingerprint = "|".join(map(str, (
                _PAGE_CACHE_VERSION, pdf_path, stat.st_size, stat.st_mtime_ns,
                key[1], edge_limit, pixel_limit, focus,
            )))
            digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:32]
            image_path = cache_root / f"page-{digest}.png"
            # Refuse an existing symlink, including one that points outside cache.
            if image_path.is_symlink():
                log.debug("Source-page cache symlink skipped: %s", image_path.name)
                continue
            with renderer.open(str(pdf_path)) as document:
                if document.needs_pass or not 0 < len(document) <= 2000:
                    continue
                if key[1] >= len(document):
                    log.debug("Selected source page outside PDF: %s page %s", key[0], key[1] + 1)
                    continue
                page = document.load_page(key[1])
                rect = page.rect
                clip = (renderer.Rect(rect.x0+rect.width*focus[0]/1000,
                                      rect.y0+rect.height*focus[1]/1000,
                                      rect.x0+rect.width*focus[2]/1000,
                                      rect.y0+rect.height*focus[3]/1000) if focus else None)
                width, height = (float(clip.width),float(clip.height)) if clip else (float(rect.width),float(rect.height))
                if not all(math.isfinite(value) and value > 0 for value in (width, height)):
                    continue
                if not _usable_cached_image(image_path, edge_limit, pixel_limit):
                    # Leave a small rounding margin so a raster ceiling cannot
                    # exceed configured dimensions or total pixels.
                    scale = min(
                        12.0 if focus else 2.0, (edge_limit - 2) / max(width, height),
                        math.sqrt((pixel_limit - 4 * edge_limit) / (width * height))
                        if pixel_limit > 4 * edge_limit else
                        math.sqrt(pixel_limit / (width * height)) * 0.98,
                    )
                    if not math.isfinite(scale) or scale <= 0:
                        continue
                    raster_options = {"matrix": renderer.Matrix(scale, scale), "alpha": False}
                    if clip is not None:
                        raster_options["clip"] = clip
                    pixmap = page.get_pixmap(**raster_options)
                    if max(pixmap.width, pixmap.height) > edge_limit or pixmap.width * pixmap.height > pixel_limit:
                        continue
                    temporary_path = cache_root / f".page-{digest}-{uuid.uuid4().hex}.tmp.png"
                    pixmap.save(str(temporary_path))
                    if not _usable_cached_image(temporary_path, edge_limit, pixel_limit):
                        continue
                    temporary_path.replace(image_path)
                    temporary_path = None
                try:
                    page_text = str(page.get_text("text", **({"clip":clip} if clip is not None else {})) or "").strip()[:2400]
                except Exception:
                    page_text = ""
            nearby_text = page_text or str(source.get("raw_text") or source.get("nearby_text") or "")[:2400]
            results.append({
                "file_ref": key[0], "page_idx": key[1], "content_type": "image",
                "caption": (f"Original PDF focus: {source.get('focus_name', 'selected source region')}, page {key[1]+1} from {key[0]}"
                            if focus else f"Original PDF full page {key[1] + 1} from {key[0]}"),
                "nearby_text": nearby_text, "raw_text": nearby_text,
                "table_body": "", "table_text": "",
                "image_path": str(image_path), "resolved_image_path": str(image_path),
                "score": source.get("score", 0),
                "source_kind": "original_pdf_focus" if focus else "original_pdf_page", "original_pdf_path": str(pdf_path),
                "focus_bbox": focus,
            })
        except Exception as error:
            log.debug("Source-page evidence skipped for %s page %s: %s", key[0], key[1] + 1, error)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
    return results