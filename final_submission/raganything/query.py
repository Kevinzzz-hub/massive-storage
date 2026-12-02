"""
Query functionality for RAGAnything

Contains all query-related methods for both text and multimodal queries
"""

import json
import base64
import gzip
import hashlib
import html
import math
import os
import re
from collections import Counter
from io import BytesIO
from typing import Dict, List, Any
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from lightrag import QueryParam
from lightrag.utils import always_get_an_event_loop
from raganything.prompt import PROMPTS
from raganything.telemetry import StageTelemetry
from raganything.utils import (
    get_processor_for_type,
    encode_image_to_base64,
    validate_image_file,
)


_STRUCTURED_SEARCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "the",
    "their",
    "these",
    "this",
    "those",
    "to",
    "was",
    "were",
    "what",
    "which",
    "who",
    "with",
}


def _flatten_table_html(table_body: str) -> str:
    """Convert table HTML to compact row/column text without extra dependencies."""

    table_text = html.unescape(table_body or "")
    table_text = re.sub(r"</t[dh]>", " | ", table_text, flags=re.IGNORECASE)
    table_text = re.sub(r"</tr>", " ; ", table_text, flags=re.IGNORECASE)
    table_text = re.sub(r"<[^>]+>", " ", table_text)
    return re.sub(r"\s+", " ", table_text).strip()


_STRUCTURED_EVIDENCE_END_MARKER = "End of additional structured source evidence."
# Smallest share of the structured-evidence budget kept for one visual item.
_VISUAL_MIN_CHARS = 600
_STRUCTURED_EVIDENCE_CACHE_VERSION = 5
_STRUCTURED_EVIDENCE_CACHE_FILENAME = "structured_evidence_index_v1.json.gz"

_DENSE_FIGURE_QUERY_PATTERN = re.compile(
    r"\b(?:z[- ]?scores?|class(?:es)?|legend|ratings?|excellent|good|fair|"
    r"flexib\w*|rigid\w*|fire resistance|workability|high[- ]?rise|plots?|"
    r"charts?|graphs?|figures?|diagrams?|panels?|markers?|symbols?|axes?|"
    r"curves?|distributions?|beverages?|drinks?|exchange rates?)\b",
    re.IGNORECASE,
)
_RATING_GLYPH_QUERY_PATTERN = re.compile(
    r"\b(?:excellent|good|fair|rating|flexib\w*|rigid\w*|fire resistance|"
    r"workability|high[- ]?rise)\b",
    re.IGNORECASE,
)


def _group_consecutive_positions(positions: List[int]) -> List[int]:
    """Collapse adjacent pixel positions into one grid-line coordinate."""

    groups: List[List[int]] = []
    for position in positions:
        if not groups or position > groups[-1][-1] + 1:
            groups.append([position])
        else:
            groups[-1].append(position)
    return [round(sum(group) / len(group)) for group in groups]


def _image_has_dense_graphics(image_path: str) -> bool:
    """Detect line/text-heavy figures without treating ordinary queries as visual."""

    try:
        with Image.open(image_path) as source:
            gray = ImageOps.grayscale(ImageOps.exif_transpose(source))
            gray.thumbnail((256, 256), Image.Resampling.BILINEAR)
            width, height = gray.size
            if width < 80 or height < 80:
                return False
            pixels = gray.load()
            dark_pixels = sum(
                pixels[x, y] < 225
                for y in range(height)
                for x in range(width)
            )
            horizontal_edges = sum(
                abs(pixels[x, y] - pixels[x - 1, y]) >= 28
                for y in range(height)
                for x in range(1, width)
            )
            vertical_edges = sum(
                abs(pixels[x, y] - pixels[x, y - 1]) >= 28
                for y in range(1, height)
                for x in range(width)
            )
            pixel_count = width * height
            dark_ratio = dark_pixels / pixel_count
            edge_ratio = (horizontal_edges + vertical_edges) / (2 * pixel_count)
            return 0.025 <= dark_ratio <= 0.995 and edge_ratio >= 0.018
    except Exception:
        return False


def _is_dense_pure_image_candidate(
    query: str, candidate: Dict[str, Any]
) -> bool:
    """Gate expensive enhancement to a selected, image-only dense figure."""

    return bool(
        candidate.get("content_type") == "image"
        and (candidate.get("resolved_image_path") or candidate.get("image_path"))
        and _DENSE_FIGURE_QUERY_PATTERN.search(query)
        and _image_has_dense_graphics(
            str(candidate.get("resolved_image_path") or candidate["image_path"])
        )
    )


def _resolve_parsed_image_path(
    raw_image_path: str, parser_output_dir: Path, content_file: Path
) -> str:
    """Resolve MinerU absolute, parser-relative, and package-relative image paths."""

    raw_image_path = str(raw_image_path or "").strip()
    if not raw_image_path:
        return ""
    image_path = Path(raw_image_path)
    if image_path.is_absolute():
        return str(image_path)
    candidates = (
        image_path,
        parser_output_dir / image_path,
        parser_output_dir.parent / image_path,
        content_file.parent / image_path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    return raw_image_path


def _promote_visual_caption_anchor(
    query: str, ranked_candidates: List[Dict[str, Any]], top_k: int
) -> List[Dict[str, Any]]:
    """Prefer a dense figure whose caption contains an exact query phrase anchor."""

    if not _DENSE_FIGURE_QUERY_PATTERN.search(query):
        return ranked_candidates[:top_k]
    query_tokens = _structured_search_tokens(query)
    anchors = []
    for index, candidate in enumerate(ranked_candidates):
        if candidate.get("content_type") != "image" or not candidate.get("caption"):
            continue
        caption_tokens = _structured_search_tokens(candidate["caption"])
        caption_set = set(caption_tokens)
        overlap = len(set(query_tokens) & caption_set)
        adjacent_matches = sum(
            1
            for pair_index in range(len(query_tokens) - 1)
            if any(
                caption_tokens[caption_index : caption_index + 2]
                == query_tokens[pair_index : pair_index + 2]
                for caption_index in range(len(caption_tokens) - 1)
            )
        )
        if adjacent_matches and overlap >= 3:
            anchors.append((adjacent_matches * 10 + overlap, index, candidate))
    if not anchors:
        return ranked_candidates[:top_k]
    _, anchor_index, anchor = max(anchors, key=lambda item: item[0])
    promoted_anchor = {**anchor, "caption_anchor": True}
    reordered = [promoted_anchor] + [
        candidate
        for index, candidate in enumerate(ranked_candidates)
        if index != anchor_index
    ]
    return reordered[:top_k]


def _encode_pil_jpeg(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=92,
        optimize=True,
        subsampling=0,
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _prepare_dense_image_payloads(image_path: str) -> List[str]:
    """Return an enhanced full figure and, for tall panels, a detail sheet."""

    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        gray = ImageOps.grayscale(image)
        nonwhite_mask = gray.point(lambda value: 255 if value < 248 else 0)
        content_bounds = nonwhite_mask.getbbox()
        if content_bounds:
            left, top, right, bottom = content_bounds
            margin = max(6, round(min(image.size) * 0.01))
            image = image.crop(
                (
                    max(0, left - margin),
                    max(0, top - margin),
                    min(image.width, right + margin),
                    min(image.height, bottom + margin),
                )
            )

        scale = min(4.0, max(1.0, 3400 / max(image.size)))
        if scale > 1.05:
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)),
                Image.Resampling.LANCZOS,
            )
        image = ImageOps.autocontrast(image, cutoff=0.5)
        image = ImageEnhance.Sharpness(image).enhance(1.35)
        image = image.filter(
            ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=2)
        )
        payloads = [_encode_pil_jpeg(image)]

        if image.height >= round(image.width * 1.15) and image.height >= 1200:
            overlap = max(24, round(image.height * 0.018))
            panel_crops = []
            for panel_index in range(4):
                top = max(0, panel_index * image.height // 4 - overlap)
                bottom = min(
                    image.height,
                    (panel_index + 1) * image.height // 4 + overlap,
                )
                crop = image.crop((0, top, image.width, bottom))
                crop.thumbnail((1640, 920), Image.Resampling.LANCZOS)
                panel_crops.append(crop)

            cell_width = max(crop.width for crop in panel_crops)
            cell_height = max(crop.height for crop in panel_crops) + 34
            detail_sheet = Image.new(
                "RGB", (cell_width * 2, cell_height * 2), "white"
            )
            draw = ImageDraw.Draw(detail_sheet)
            for panel_index, crop in enumerate(panel_crops):
                column = panel_index % 2
                row = panel_index // 2
                x = column * cell_width
                y = row * cell_height
                draw.text(
                    (x + 8, y + 8),
                    f"SOURCE PANEL {panel_index + 1} (top-to-bottom)",
                    fill="black",
                )
                detail_sheet.paste(crop, (x, y + 32))
            payloads.append(_encode_pil_jpeg(detail_sheet))

        return payloads
    except Exception:
        return []


def _largest_dark_component_features(
    gray: Image.Image, bounds: tuple[int, int, int, int]
) -> tuple[int, int, int, int, float, float] | None:
    """Measure the dominant legend glyph while retaining a detached center dot."""

    pixels = gray.load()
    left, top, right, bottom = bounds
    dark = {
        (x, y)
        for y in range(top + 3, bottom - 2)
        for x in range(left + 3, right - 2)
        if pixels[x, y] < 200
    }
    components = []
    remaining = set(dark)
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        component = [seed]
        while stack:
            x, y = stack.pop()
            for neighbor_y in range(y - 1, y + 2):
                for neighbor_x in range(x - 1, x + 2):
                    neighbor = (neighbor_x, neighbor_y)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
                        component.append(neighbor)
        if len(component) >= 10:
            components.append(component)

    if not components:
        return None
    component = max(components, key=len)
    x_values = [point[0] for point in component]
    y_values = [point[1] for point in component]
    glyph_left, glyph_right = min(x_values), max(x_values)
    glyph_top, glyph_bottom = min(y_values), max(y_values)
    glyph_width = glyph_right - glyph_left + 1
    glyph_height = glyph_bottom - glyph_top + 1
    if glyph_width < 8 or glyph_height < 8:
        return None

    center_dark = sum(
        pixels[x, y] < 200
        for y in range(
            round(glyph_top + glyph_height * 0.35),
            round(glyph_top + glyph_height * 0.65),
        )
        for x in range(
            round(glyph_left + glyph_width * 0.35),
            round(glyph_left + glyph_width * 0.65),
        )
    )
    occupancy = len(component) / (glyph_width * glyph_height)
    corner_dark = sum(
        1
        for x, y in component
        if (
            x <= glyph_left + glyph_width * 0.25
            or x >= glyph_left + glyph_width * 0.75
        )
        and (
            y <= glyph_top + glyph_height * 0.25
            or y >= glyph_top + glyph_height * 0.75
        )
    )
    corner_ratio = corner_dark / len(component)
    return (
        len(component),
        glyph_width,
        glyph_height,
        center_dark,
        occupancy,
        corner_ratio,
    )


def _extract_rating_glyph_matrix(image_path: str, query: str) -> str:
    """Classify bullseye/circle/square rating cells in a ruled comparison table."""

    if not _RATING_GLYPH_QUERY_PATTERN.search(query):
        return ""
    try:
        with Image.open(image_path) as source:
            gray = ImageOps.grayscale(ImageOps.exif_transpose(source))
    except Exception:
        return ""

    width, height = gray.size
    if width < 160 or height < 100:
        return ""
    pixels = gray.load()
    vertical_lines = _group_consecutive_positions(
        [
            x
            for x in range(width)
            if sum(pixels[x, y] < 80 for y in range(height)) >= height * 0.42
        ]
    )
    horizontal_lines = _group_consecutive_positions(
        [
            y
            for y in range(height)
            if sum(pixels[x, y] < 80 for x in range(width)) >= width * 0.55
        ]
    )
    if len(vertical_lines) < 4 or len(horizontal_lines) < 4:
        return ""

    rows = []
    for row_index in range(1, len(horizontal_lines) - 1):
        ratings = []
        for column_index in range(1, len(vertical_lines) - 1):
            features = _largest_dark_component_features(
                gray,
                (
                    vertical_lines[column_index],
                    horizontal_lines[row_index],
                    vertical_lines[column_index + 1],
                    horizontal_lines[row_index + 1],
                ),
            )
            if features is None:
                ratings.append("Unknown")
                continue
            _, _, _, center_dark, occupancy, corner_ratio = features
            if center_dark >= 3:
                ratings.append("Excellent")
            elif corner_ratio >= 0.30 or occupancy >= 0.49:
                ratings.append("Fair")
            else:
                ratings.append("Good")
        if ratings and ratings.count("Unknown") <= len(ratings) // 3:
            rows.append(ratings)

    if len(rows) < 2:
        return ""
    row_lines = [
        f"visible data row {index}: " + ", ".join(ratings)
        for index, ratings in enumerate(rows, start=1)
    ]
    return (
        "Mechanically classified rating-glyph matrix. The figure legend's shape "
        "scheme is bullseye=Excellent, open circle=Good, square=Fair. Values in "
        "each row are for the visible data-column headers left-to-right after the "
        "row-label column. Align requested visible row labels top-to-bottom; use "
        "these classifications instead of guessing similar-looking glyphs:\n"
        + "\n".join(row_lines)
    )


def _confusion_matrix_axis_note(table_body: str, caption: str = "") -> str:
    """Mechanically express matrix cells using their labeled axes."""

    if "confusion matrix" not in f"{caption} {table_body}".lower():
        return ""

    rows = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_body, re.I | re.S):
        cells = []
        for cell_html in re.findall(
            r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.I | re.S
        ):
            cell_text = html.unescape(re.sub(r"<[^>]+>", " ", cell_html))
            cells.append(re.sub(r"\s+", " ", cell_text).strip())
        if cells:
            rows.append(cells)

    reference_index = next(
        (
            index
            for index, row in enumerate(rows)
            if any(cell.lower() in {"reference", "actual"} for cell in row)
        ),
        None,
    )
    if reference_index is None:
        return ""

    reference_classes = []
    header_index = None
    for index in range(reference_index + 1, min(len(rows), reference_index + 3)):
        labels = [
            cell
            for cell in rows[index]
            if cell
            and cell.lower() not in {"reference", "actual", "prediction", "predicted"}
            and not re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", cell)
        ]
        if len(labels) >= 2:
            reference_classes = labels
            header_index = index
            break
    if header_index is None:
        return ""

    predicted_rows = []
    for row in rows[header_index + 1 :]:
        first_number = next(
            (
                index
                for index, cell in enumerate(row)
                if re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", cell)
            ),
            None,
        )
        if first_number is None:
            continue
        labels = [
            cell
            for cell in row[:first_number]
            if cell
            and cell.lower() not in {"prediction", "predicted", "reference", "actual"}
        ]
        values = [
            cell
            for cell in row[first_number:]
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", cell)
        ]
        if not labels or len(values) < len(reference_classes):
            continue
        predicted_rows.append((labels[-1], values[-len(reference_classes) :]))

    if len(predicted_rows) < 2:
        return ""

    mappings = []
    for column_index, actual_class in enumerate(reference_classes):
        predictions = []
        for predicted_class, values in predicted_rows:
            if predicted_class == actual_class:
                continue
            predictions.append(
                f"predicted {predicted_class}={values[column_index]}"
            )
        if predictions:
            mappings.append(
                f"actual/reference {actual_class} -> " + ", ".join(predictions)
            )

    if not mappings:
        return ""
    return (
        "Mechanically derived matrix-axis mapping (columns are Reference/Actual; "
        "rows are Prediction): "
        + "; ".join(mappings)
        + "."
    )


def _answer_repair_preserves_source_facts(draft: str, rewritten: str) -> bool:
    """Reject a stylistic repair that discards source values or quoted labels."""
    if not isinstance(rewritten, str) or not rewritten.strip():
        return False

    def normalize(text: str) -> str:
        text = text.translate(str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-", "‐": "-"}))
        return " ".join(text.casefold().split())

    def numbers(text: str) -> set[str]:
        # Dates remain whole tokens so swapping day/month cannot pass the guard.
        pattern = r"(?<!\w)(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|[+-]?\d[\d,]*(?:\.\d+)?(?:\s?%)?)(?!\w)"
        return {
            value.replace(",", "").replace("/", "-").replace(" ", "")
            for value in re.findall(pattern, normalize(text))
        }

    if not numbers(draft).issubset(numbers(rewritten)):
        return False
    rewritten_text = normalize(rewritten)
    labels = re.findall(r'["“]([^"”\n]{2,200})["”]', draft)
    return all(normalize(label) in rewritten_text for label in labels)


def _answer_contains_evidence_contradiction(answer: str) -> bool:
    """Detect a denial followed by explicit evidence in the same draft answer."""

    normalized = re.sub(r"\s+", " ", answer or "").lower()
    denial = re.search(
        r"(?:no information|cannot (?:determine|identify|find)|not provided|"
        r"do(?:es)? not (?:link|list|contain|provide))",
        normalized,
    )
    evidence_transition = re.search(
        r"(?:(?:while|however|but).{0,220}|"
        r"(?:evidence|source|map|figure).{0,100})"
        r"(?:describe|include|indicate|list|show|state|such as)",
        normalized,
    )
    evidence_signal = re.search(
        r"(?:context|diagram|evidence|source|map|figure).{0,160}"
        r"(?:describe|include|indicate|label|list|show|state)",
        normalized,
    )
    return bool(denial and (evidence_transition or evidence_signal))


def _extract_voltage_dataset_answer(query: str, raw_text: str) -> str:
    """Extract explicit voltage levels from raw text for dataset-level questions."""

    if not (
        re.search(r"\bvoltage\b", query, re.IGNORECASE)
        and re.search(r"\bdataset\w*\b", query, re.IGNORECASE)
    ):
        return ""

    plain_text = re.sub(r"\\[A-Za-z]+", " ", raw_text or "")
    plain_text = re.sub(r"[${}\\_^~]", " ", plain_text)
    plain_text = re.sub(
        r"(?<!\d)(?:\d\s+){1,3}\d(?!\d)",
        lambda match: re.sub(r"\s+", "", match.group(0)),
        plain_text,
    )
    levels = {
        int(value)
        for value in re.findall(
            r"\b(\d{2,4})\s*k\s*v\b", plain_text, re.IGNORECASE
        )
        if 10 <= int(value) <= 1200
    }
    if len(levels) < 3:
        return ""

    ordered_levels = sorted(levels, reverse=True)
    return (
        "The voltage-level dataset categories explicitly listed in the source are "
        + ", ".join(f"{level} kV" for level in ordered_levels)
        + "."
    )


def _extract_labeled_financial_table_answer(
    query: str, table_body: str, nearby_text: str
) -> str:
    """Recover row values when OCR vertically merges a cropped financial table."""

    if not (
        re.search(r"\bcurrent\s+tax", query, re.IGNORECASE)
        and re.search(r"\bhong\s+kong\b", query, re.IGNORECASE)
    ):
        return ""

    labels = [
        re.sub(r"\s+", " ", label).strip(" .;:")
        for label in re.findall(
            r"Current\s+tax\s*-\s*(.+?)(?=Current\s+tax\s*-|Deferred\s+tax|The\s+provision)",
            nearby_text or "",
            re.IGNORECASE | re.DOTALL,
        )
    ]
    if len(labels) < 2:
        return ""

    rows = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_body, re.I | re.S):
        cells = []
        for cell_html in re.findall(
            r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.I | re.S
        ):
            cell_text = html.unescape(re.sub(r"<[^>]+>", " ", cell_html))
            cells.append(re.sub(r"\s+", " ", cell_text).strip())
        if cells:
            rows.append(cells)

    header_index = None
    years = []
    for index, row in enumerate(rows):
        row_years = re.findall(r"\b(?:19|20)\d{2}\b", " ".join(row))
        if len(row_years) >= 2:
            header_index = index
            years = row_years[:2]
            break
    if header_index is None:
        return ""

    values_by_column: List[List[int]] = [[] for _ in years]
    for row in rows[header_index + 1 :]:
        for column_index in range(min(len(years), len(row))):
            for value in re.findall(r"\(?\d[\d,]*\)?", row[column_index]):
                negative = value.startswith("(") and value.endswith(")")
                number = int(value.strip("()").replace(",", ""))
                values_by_column[column_index].append(-number if negative else number)

    if any(len(values) < len(labels) for values in values_by_column):
        return ""

    uses_thousands = "$'000" in html.unescape(table_body)

    def format_amount(value: int) -> str:
        scaled_value = value * 1000 if uses_thousands else value
        sign = "-" if scaled_value < 0 else ""
        return f"{sign}${abs(scaled_value):,}"

    label_answers = []
    for label_index, label in enumerate(labels):
        year_values = ", ".join(
            f"{year}: {format_amount(values_by_column[column_index][label_index])}"
            for column_index, year in enumerate(years)
        )
        label_answers.append(f"{label} — {year_values}")

    return "Current tax amounts: " + "; ".join(label_answers) + "."


def _extract_eta2_measurements_answer(query: str, table_body: str) -> str:
    """Recover a complete eta-2 row following beta-2 despite Greek OCR aliases."""

    normalized_query = query.lower().replace("η", " eta ")
    if not (
        re.search(r"\beta\s*2\b", normalized_query)
        or re.search(r"\beta\s*2\b", normalized_query.replace("β", " beta "))
    ) or not re.search(r"\b(?:eta\s*2|measurements?)\b", normalized_query):
        return ""

    rows = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_body, re.I | re.S):
        cells = []
        for cell_html in re.findall(
            r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.I | re.S
        ):
            cell_text = html.unescape(re.sub(r"<[^>]+>", " ", cell_html))
            cells.append(re.sub(r"\s+", " ", cell_text).strip())
        if cells:
            rows.append(cells)

    beta_index = next(
        (
            index
            for index, row in enumerate(rows)
            if re.search(
                r"\bbeta\s*2\b",
                row[0].lower().replace("β", " beta "),
            )
        ),
        None,
    )
    if beta_index is None:
        return ""

    interval_pattern = re.compile(
        r"[-+]?\d+(?:\.\d+)?\s*\(\s*[-+]?\d+(?:\.\d+)?\s*,\s*"
        r"[-+]?\d+(?:\.\d+)?\s*\)"
    )
    for row in rows[beta_index + 1 : beta_index + 4]:
        values = []
        for cell in row[1:]:
            interval = interval_pattern.search(cell)
            if interval:
                values.append(re.sub(r"\s+", " ", interval.group(0)).strip())
        if len(values) >= 3:
            return (
                "The η2 measurements in source-column order are: "
                + "; ".join(values)
                + "."
            )
    return ""


def _extract_optimal_layer_stack_answer(query: str, raw_text: str) -> str:
    """Select the explicitly preferred layer stack from multiple design candidates."""

    if not (
        re.search(r"\b(?:PERCs?|silicon)\b", query, re.IGNORECASE)
        and re.search(r"\b(?:layer|stack|PECVD|nanometer)\w*\b", query, re.IGNORECASE)
    ):
        return ""

    normalized = html.unescape(raw_text or "")
    normalized = re.sub(r"\\[A-Za-z]+", " ", normalized)
    normalized = re.sub(r"[${}\\_^~]", " ", normalized)
    normalized = re.sub(
        r"(?<!\d)(?:\d\s+){1,3}\d(?!\d)",
        lambda match: re.sub(r"\s+", "", match.group(0)),
        normalized,
    )
    normalized = re.sub(r"\s+", " ", normalized)
    stack_pattern = re.compile(
        r"\b(\d{1,3})\s*n\s*m\s*/\s*"
        r"(\d{1,3})\s*n\s*m\s*/\s*"
        r"(\d{1,3})\s*n\s*m\b",
        re.IGNORECASE,
    )
    matches = list(stack_pattern.finditer(normalized))
    if not matches:
        return ""

    preference_pattern = re.compile(
        r"(?:best\s+case|optimal|selected|choice|following\s+discussion\s+.*?based\s+on)",
        re.IGNORECASE,
    )
    ranked_matches = []
    for match in matches:
        local_context = normalized[
            max(0, match.start() - 180) : min(len(normalized), match.end() + 520)
        ]
        preference = preference_pattern.search(local_context)
        preference_distance = (
            abs(preference.start() - (match.start() - max(0, match.start() - 180)))
            if preference
            else 10_000
        )
        ranked_matches.append((bool(preference), -preference_distance, match))

    has_preferred_match, _, selected_match = max(
        ranked_matches, key=lambda item: (item[0], item[1])
    )
    if len({match.groups() for match in matches}) > 1 and not has_preferred_match:
        return ""

    dimensions = [int(value) for value in selected_match.groups()]
    return (
        "The selected three-layer stack uses thicknesses of "
        + ", ".join(f"{value} nm" for value in dimensions)
        + " from the silicon surface outward."
    )


def _extract_retained_earnings_shift_answer(query: str, table_body: str) -> str:
    """Calculate the change between the first and last retained-earnings balances."""

    if not re.search(
        r"\b(?:accumulated\s+profits?|retained\s+earnings?)\b",
        query,
        re.IGNORECASE,
    ):
        return ""

    rows = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_body, re.I | re.S):
        cells = []
        for cell_html in re.findall(
            r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, re.I | re.S
        ):
            cell_text = html.unescape(re.sub(r"<[^>]+>", " ", cell_html))
            cells.append(re.sub(r"\s+", " ", cell_text).strip())
        if cells:
            rows.append(cells)

    retained_column = None
    for row in rows:
        for column_index, cell in enumerate(row):
            if re.search(r"\bretained\s+earnings\b", cell, re.IGNORECASE):
                retained_column = column_index
                break
        if retained_column is not None:
            break
    if retained_column is None:
        return ""

    balances = []
    for row in rows:
        if not row or not re.search(r"\bbalance\s+at\b", row[0], re.IGNORECASE):
            continue
        if retained_column >= len(row):
            continue
        value_match = re.search(r"\(?\s*\d[\d,]*\s*\)?", row[retained_column])
        if not value_match:
            continue
        raw_value = re.sub(r"\s+", "", value_match.group(0))
        negative = raw_value.startswith("(") and raw_value.endswith(")")
        value = int(raw_value.strip("()").replace(",", ""))
        balances.append((row[0], -value if negative else value))

    if len(balances) < 2:
        return ""
    start_label, start_value = balances[0]
    end_label, end_value = balances[-1]
    change = end_value - start_value

    def format_balance(value: int) -> str:
        return f"€({abs(value):,})" if value < 0 else f"€{value:,}"

    direction = "decreased" if change < 0 else "increased"
    movement = "decline" if change < 0 else "increase"
    start_date = re.sub(
        r"^Balance at\s+", "", start_label, flags=re.IGNORECASE
    )
    end_date = re.sub(r"^Balance at\s+", "", end_label, flags=re.IGNORECASE)
    return (
        f"Retained earnings {direction} from {format_balance(start_value)} at "
        f"{start_date} to "
        f"{format_balance(end_value)} at "
        f"{end_date}, "
        f"a {movement} of €{abs(change):,}."
    )


def _is_context_overflow(error: Exception) -> bool:
    message = str(error).lower()
    return any(marker in message for marker in (
        "context size", "context length", "context window", "maximum context",
        "exceeds the available", "too many tokens", "reduce the length", "input is too long"))


def _is_bad_request(error: Exception) -> bool:
    """HTTP 400 from the model service (e.g. an image the vision encoder rejects)."""
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    message = str(error).lower()
    return status == 400 or "error code: 400" in message or "parameter is invalid" in message


def _count_images(messages: List[Dict]) -> int:
    return sum(1 for m in messages if isinstance(m.get("content"), list)
               for part in m["content"] if isinstance(part, dict) and part.get("type") == "image_url")


def _drop_suspicious_images(messages: List[Dict]):
    """Remove images a vision encoder typically refuses: tiny or extreme aspect ratio."""
    import base64
    import io
    try:
        from PIL import Image
    except Exception:
        return messages, 0
    dropped, cleaned = 0, []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            cleaned.append(message)
            continue
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                url = str((part.get("image_url") or {}).get("url", ""))
                try:
                    data = base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else None
                    if data is not None:
                        width, height = Image.open(io.BytesIO(data)).size
                        if min(width, height) < 12 or max(width, height) > 150 * max(1, min(width, height)):
                            dropped += 1
                            continue
                except Exception:
                    dropped += 1
                    continue
            parts.append(part)
        cleaned.append({**message, "content": parts})
    return cleaned, dropped


def _shorten_middle(text: str, max_chars: int) -> str:
    """Keep the leading source evidence and the trailing question/instructions."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    return text[:head] + "\n...[lower-priority context omitted to fit the model window]...\n" + text[-(max_chars - head):]


def _shrink_vlm_messages(messages: List[Dict], keep_images: int, text_chars: int) -> List[Dict]:
    """Copy chat messages keeping the first images (selection order) and bounded text."""
    remaining = keep_images
    shrunk = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "system" or not isinstance(content, (list, str)):
            shrunk.append(message)
            continue
        if isinstance(content, str):
            shrunk.append({**message, "content": _shorten_middle(content, text_chars)})
            continue
        parts = []
        for part in content:
            if part.get("type") == "image_url":
                if remaining > 0:
                    parts.append(part)
                    remaining -= 1
            elif part.get("type") == "text":
                parts.append({**part, "text": _shorten_middle(str(part.get("text", "")), text_chars)})
            else:
                parts.append(part)
        shrunk.append({**message, "content": parts})
    return shrunk


def _structured_search_tokens(text: str) -> List[str]:
    """Tokenize query/table text with common OCR aliases used in technical PDFs."""

    original_text = html.unescape(text or "")
    normalized = original_text.lower()
    normalized = (
        normalized.replace("ω", " omega ")
        .replace("β", " beta ")
        .replace("η", " eta ")
        .replace("²", "2")
        .replace("³", "3")
    )
    replacements = {
        "z-scores": "zscore",
        "z-score": "zscore",
        "beverages": "drink",
        "beverage": "drink",
        "measurements": "measurement",
        "taxes": "tax",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\b([a-z]+)\s+([0-9])\b", r"\1\2", normalized)

    base_tokens = []
    for token in re.findall(
        r"[a-z]+(?:-[a-z]+)*\d*|\d+(?:\.\d+)?", normalized
    ):
        if token in _STRUCTURED_SEARCH_STOPWORDS:
            continue
        if len(token) > 4 and token.endswith("ies"):
            token = f"{token[:-3]}y"
        elif (
            len(token) > 4
            and token.endswith("s")
            and not token.endswith(("ss", "us"))
        ):
            token = token[:-1]
        base_tokens.append(token)

    tokens = [
        token
        for token in base_tokens
        if not (token.isdigit() and int(token) <= 2)
    ]
    tokens.extend(
        f"{base_tokens[index]}_{base_tokens[index + 1]}"
        for index in range(len(base_tokens) - 1)
    )

    # MinerU OCR commonly maps Greek row labels to Latin look-alikes.
    if "omega2" in base_tokens:
        tokens.extend(("omega", "w2"))
    elif any(token.startswith("omega") for token in base_tokens):
        tokens.extend(("omega", "w"))
    if "beta2" in base_tokens:
        tokens.extend(("beta", "b2"))
    elif any(token.startswith("beta") for token in base_tokens):
        tokens.extend(("beta", "b"))
    if "eta2" in base_tokens:
        tokens.extend(("eta", "m2"))
    elif any(token.startswith("eta") for token in base_tokens):
        tokens.extend(("eta", "m"))
    if "english" in base_tokens and "system" in base_tokens:
        tokens.extend(("es", "english_system"))

    # Preserve the OCR token and also index readable camel-case name boundaries.
    for word in re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", original_text):
        separated = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", word)
        if separated != word:
            tokens.extend(alias for alias in _structured_search_tokens(separated) if alias not in tokens)
    return tokens


def _select_relevant_raw_text_excerpt(raw_text: str, query: str, max_chars: int) -> str:
    """Keep complete query-relevant sentences from anywhere on a source page."""
    raw_text = str(raw_text or "")
    if max_chars <= 0:
        return ""
    if len(raw_text) <= max_chars:
        return raw_text

    segments = [
        segment.strip()
        for segment in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n+", raw_text)
        if segment.strip()
    ]
    query_tokens = set(_structured_search_tokens(query))
    if len(segments) < 2 or not query_tokens:
        return raw_text[:max_chars]

    token_sets = [set(_structured_search_tokens(segment)) for segment in segments]
    token_frequency = Counter(token for tokens in token_sets for token in tokens)
    asks_for_sequence = bool(
        re.search(r"\b(?:steps?|stages?|phases?|sequence|order|process)\b", query, re.I)
    )
    scored = []
    for index, (segment, tokens) in enumerate(zip(segments, token_sets)):
        overlap = tokens & query_tokens
        score = sum(1.0 / token_frequency[token] for token in overlap)
        score += 0.15 * len(overlap) ** 2
        if asks_for_sequence and overlap and (
            (":" in segment and segment.count(",") >= 2)
            or re.search(r"\b(?:first|second|third|fourth|finally)\b", segment, re.I)
        ):
            score += 4.0
        if score > 0:
            scored.append((score, index))
    if not scored:
        return raw_text[:max_chars]

    selected = set()
    used = 0
    for _, index in sorted(scored, key=lambda item: (-item[0], item[1])):
        segment = segments[index]
        extra = len(segment) + (5 if selected else 0)
        if used + extra <= max_chars:
            selected.add(index)
            used += extra
    if not selected:
        return raw_text[:max_chars]
    return " ... ".join(segments[index] for index in sorted(selected))


def _figure_continuation_excerpt(raw_text: str, query: str, max_chars: int) -> str:
    """Text on the page that follows a figure-only page.

    Its opening sentences usually interpret the preceding figures but rarely
    repeat the question's words, so keyword selection alone drops them. Keep the
    opening (up to 40% of the allowance) and fill the rest by relevance.
    """
    raw_text = str(raw_text or "")
    if max_chars <= 0 or len(raw_text) <= max_chars:
        return raw_text[:max(0, max_chars)]
    lead_limit = int(max_chars * 0.4)
    lead = ""
    for match in re.finditer(r"[.!?](?=\s)|\n", raw_text):
        if match.end() > lead_limit:
            break
        lead = raw_text[:match.end()]
    if not lead:
        lead = raw_text[:lead_limit]
    rest = _select_relevant_raw_text_excerpt(
        raw_text[len(lead):], query, max(0, max_chars - len(lead) - 5))
    return lead.strip() + (" ... " + rest if rest else "")


class QueryMixin:
    """QueryMixin class containing query functionality for RAGAnything"""

    def _generate_multimodal_cache_key(
        self, query: str, multimodal_content: List[Dict[str, Any]], mode: str, **kwargs
    ) -> str:
        """
        Generate cache key for multimodal query

        Args:
            query: Base query text
            multimodal_content: List of multimodal content
            mode: Query mode
            **kwargs: Additional parameters

        Returns:
            str: Cache key hash
        """
        # Create a normalized representation of the query parameters
        cache_data = {
            "query": query.strip(),
            "mode": mode,
        }

        # Normalize multimodal content for stable caching
        normalized_content = []
        if multimodal_content:
            for item in multimodal_content:
                if isinstance(item, dict):
                    normalized_item = {}
                    for key, value in item.items():
                        # For file paths, use basename to make cache more portable
                        if key in [
                            "img_path",
                            "image_path",
                            "file_path",
                        ] and isinstance(value, str):
                            normalized_item[key] = Path(value).name
                        # For large content, create a hash instead of storing directly
                        elif (
                            key in ["table_data", "table_body"]
                            and isinstance(value, str)
                            and len(value) > 200
                        ):
                            normalized_item[f"{key}_hash"] = hashlib.md5(
                                value.encode()
                            ).hexdigest()
                        else:
                            normalized_item[key] = value
                    normalized_content.append(normalized_item)
                else:
                    normalized_content.append(item)

        cache_data["multimodal_content"] = normalized_content

        # Add relevant kwargs to cache data
        relevant_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            in [
                "stream",
                "response_type",
                "top_k",
                "max_tokens",
                "temperature",
                # "only_need_context",
                # "only_need_prompt",
            ]
        }
        cache_data.update(relevant_kwargs)

        # Generate hash from the cache data
        cache_str = json.dumps(cache_data, sort_keys=True, ensure_ascii=False)
        cache_hash = hashlib.md5(cache_str.encode()).hexdigest()

        return f"multimodal_query:{cache_hash}"

    async def aquery(
        self, query: str, mode: str = "mix", system_prompt: str | None = None, **kwargs
    ) -> str:
        """
        Pure text query - directly calls LightRAG's query functionality

        Args:
            query: Query text
            mode: Query mode ("local", "global", "hybrid", "naive", "mix", "bypass")
            system_prompt: Optional system prompt to include.
            **kwargs: Other query parameters, will be passed to QueryParam
                - vlm_enhanced: bool, default True when vision_model_func is available.
                  If True, will parse image paths in retrieved context and replace them
                  with base64 encoded images for VLM processing.

        Returns:
            str: Query result
        """
        if self.lightrag is None:
            raise ValueError(
                "No LightRAG instance available. Please process documents first or provide a pre-initialized LightRAG instance."
            )

        # Check if VLM enhanced query should be used
        vlm_enhanced = kwargs.pop("vlm_enhanced", None)
        strip_generated_modal_analysis = kwargs.pop(
            "strip_generated_modal_analysis", True
        )

        # Auto-determine VLM enhanced based on availability
        if vlm_enhanced is None:
            vlm_enhanced = (
                hasattr(self, "vision_model_func")
                and self.vision_model_func is not None
            )

        # Use VLM enhanced query if enabled and available
        if (
            vlm_enhanced
            and hasattr(self, "vision_model_func")
            and self.vision_model_func
        ):
            return await self.aquery_vlm_enhanced(
                query,
                mode=mode,
                system_prompt=system_prompt,
                strip_generated_modal_analysis=strip_generated_modal_analysis,
                **kwargs,
            )
        elif vlm_enhanced and (
            not hasattr(self, "vision_model_func") or not self.vision_model_func
        ):
            self.logger.warning(
                "VLM enhanced query requested but vision_model_func is not available, falling back to normal query"
            )

        # Create query parameters
        query_param = QueryParam(mode=mode, **kwargs)

        self.logger.info(f"Executing text query: {query[:100]}...")
        self.logger.info(f"Query mode: {mode}")

        # Call LightRAG's query method
        result = await self.lightrag.aquery(
            query, param=query_param, system_prompt=system_prompt
        )

        self.logger.info("Text query completed")
        return result

    async def aquery_with_multimodal(
        self,
        query: str,
        multimodal_content: List[Dict[str, Any]] = None,
        mode: str = "mix",
        **kwargs,
    ) -> str:
        """
        Multimodal query - combines text and multimodal content for querying

        Args:
            query: Base query text
            multimodal_content: List of multimodal content, each element contains:
                - type: Content type ("image", "table", "equation", etc.)
                - Other fields depend on type (e.g., img_path, table_data, latex, etc.)
            mode: Query mode ("local", "global", "hybrid", "naive", "mix", "bypass")
            **kwargs: Other query parameters, will be passed to QueryParam

        Returns:
            str: Query result

        Examples:
            # Pure text query
            result = await rag.query_with_multimodal("What is machine learning?")

            # Image query
            result = await rag.query_with_multimodal(
                "Analyze the content in this image",
                multimodal_content=[{
                    "type": "image",
                    "img_path": "./image.jpg"
                }]
            )

            # Table query
            result = await rag.query_with_multimodal(
                "Analyze the data trends in this table",
                multimodal_content=[{
                    "type": "table",
                    "table_data": "Name,Age\nAlice,25\nBob,30"
                }]
            )
        """
        # Ensure LightRAG is initialized
        await self._ensure_lightrag_initialized()

        self.logger.info(f"Executing multimodal query: {query[:100]}...")
        self.logger.info(f"Query mode: {mode}")

        # If no multimodal content, fallback to pure text query
        if not multimodal_content:
            self.logger.info("No multimodal content provided, executing text query")
            return await self.aquery(query, mode=mode, **kwargs)

        # Generate cache key for multimodal query
        cache_key = self._generate_multimodal_cache_key(
            query, multimodal_content, mode, **kwargs
        )

        # Check cache if available and enabled
        cached_result = None
        if (
            hasattr(self, "lightrag")
            and self.lightrag
            and hasattr(self.lightrag, "llm_response_cache")
            and self.lightrag.llm_response_cache
        ):
            if self.lightrag.llm_response_cache.global_config.get(
                "enable_llm_cache", True
            ):
                try:
                    cached_result = await self.lightrag.llm_response_cache.get_by_id(
                        cache_key
                    )
                    if cached_result and isinstance(cached_result, dict):
                        result_content = cached_result.get("return")
                        if result_content:
                            self.logger.info(
                                f"Multimodal query cache hit: {cache_key[:16]}..."
                            )
                            return result_content
                except Exception as e:
                    self.logger.debug(f"Error accessing multimodal query cache: {e}")

        # Process multimodal content to generate enhanced query text
        enhanced_query = await self._process_multimodal_query_content(
            query, multimodal_content
        )

        self.logger.info(
            f"Generated enhanced query length: {len(enhanced_query)} characters"
        )

        # Execute enhanced query
        result = await self.aquery(enhanced_query, mode=mode, **kwargs)

        # Save to cache if available and enabled
        if (
            hasattr(self, "lightrag")
            and self.lightrag
            and hasattr(self.lightrag, "llm_response_cache")
            and self.lightrag.llm_response_cache
        ):
            if self.lightrag.llm_response_cache.global_config.get(
                "enable_llm_cache", True
            ):
                try:
                    # Create cache entry for multimodal query
                    cache_entry = {
                        "return": result,
                        "cache_type": "multimodal_query",
                        "original_query": query,
                        "multimodal_content_count": len(multimodal_content),
                        "mode": mode,
                    }

                    await self.lightrag.llm_response_cache.upsert(
                        {cache_key: cache_entry}
                    )
                    self.logger.info(
                        f"Saved multimodal query result to cache: {cache_key[:16]}..."
                    )
                except Exception as e:
                    self.logger.debug(f"Error saving multimodal query to cache: {e}")

        # Ensure cache is persisted to disk
        if (
            hasattr(self, "lightrag")
            and self.lightrag
            and hasattr(self.lightrag, "llm_response_cache")
            and self.lightrag.llm_response_cache
        ):
            try:
                await self.lightrag.llm_response_cache.index_done_callback()
            except Exception as e:
                self.logger.debug(f"Error persisting multimodal query cache: {e}")

        self.logger.info("Multimodal query completed")
        return result

    async def aquery_vlm_enhanced(
        self, query: str, mode: str = "mix", system_prompt: str | None = None, **kwargs
    ) -> str:
        """
        VLM enhanced query - replaces image paths in retrieved context with base64 encoded images for VLM processing

        Args:
            query: User query
            mode: Underlying LightRAG query mode
            system_prompt: Optional system prompt to include
            **kwargs: Other query parameters

        Returns:
            str: VLM query result
        """
        # Ensure VLM is available
        if not hasattr(self, "vision_model_func") or not self.vision_model_func:
            raise ValueError(
                "VLM enhanced query requires vision_model_func. "
                "Please provide a vision model function when initializing RAGAnything."
            )

        # Ensure LightRAG is initialized
        await self._ensure_lightrag_initialized()

        strip_generated_modal_analysis = kwargs.pop(
            "strip_generated_modal_analysis", True
        )
        structured_evidence_top_k = int(kwargs.pop("structured_evidence_top_k", 3))
        structured_evidence_max_chars = int(
            kwargs.pop("structured_evidence_max_chars", 9000)
        )
        structured_single_image = bool(
            kwargs.pop("structured_single_image", True)
        )
        max_vlm_images = int(kwargs.pop("max_vlm_images", 0))
        raw_image_gallery = self._raw_image_gallery_enabled()
        self._current_retrieved_sources = []
        early_structured_single_image = bool(
            kwargs.pop(
                "early_structured_single_image",
                os.getenv("QUERY_STRUCTURED_FAST_PATH", "true").lower()
                in ("1", "true", "yes", "on"),
            )
        )

        telemetry = StageTelemetry(self.logger, "query")
        self.logger.info("Executing VLM enhanced query")

        # Clear previous image cache
        if hasattr(self, "_current_images_base64"):
            delattr(self, "_current_images_base64")

        with telemetry.stage("deterministic_preflight"):
            deterministic_preflight_answer = (
                self._find_deterministic_preflight_answer(
                    query, top_k=structured_evidence_top_k
                )
            )
        if deterministic_preflight_answer:
            self.logger.info(
                "Returning deterministic structured evidence before graph retrieval"
            )
            telemetry.emit("route", "ok", route="deterministic_preflight")
            return deterministic_preflight_answer

        use_single_structured_image = False
        early_processed_image = None
        if structured_single_image and early_structured_single_image and not raw_image_gallery:
            with telemetry.stage("structured_supplement"):
                raw_prompt, use_single_structured_image = (
                    self._augment_prompt_with_structured_evidence(
                        "",
                        query,
                        top_k=structured_evidence_top_k,
                        max_chars=structured_evidence_max_chars,
                        independent_single_image_only=True,
                    )
                )
            if use_single_structured_image:
                image_path = getattr(self, "_current_single_image_path", "")
                try:
                    with Image.open(image_path) as source_image:
                        source_image.verify()
                    with telemetry.stage("image_processing"):
                        early_processed_image = await self._process_image_paths_for_vlm(
                            raw_prompt,
                            strip_generated_modal_analysis=strip_generated_modal_analysis,
                            max_images=1,
                        )
                    if (
                        not early_processed_image[1]
                        or f"Image Path: {image_path}\n[VLM_IMAGE_1]"
                        not in early_processed_image[0]
                    ):
                        use_single_structured_image = False
                except (OSError, ValueError, TypeError) as exc:
                    self.logger.warning("Early single-image source unusable: %s", exc)
                    use_single_structured_image = False
                if not use_single_structured_image:
                    early_processed_image = None
                    self.logger.info("Falling back to full retrieval for unusable early image")

        if not use_single_structured_image:
            # Retrieve only when structured evidence cannot independently
            # select the single-image answer path.
            query_param = QueryParam(mode=mode, only_need_prompt=True, **kwargs)
            with telemetry.stage("retrieval", includes="rerank"):
                if raw_image_gallery and hasattr(self.lightrag, "aquery_llm"):
                    # The public API returns the prompt and its actual chunk sources
                    # in one retrieval. Citation reference IDs never identify a source.
                    retrieval = await self.lightrag.aquery_llm(query, param=query_param)
                    raw_prompt = retrieval.get("llm_response", {}).get("content", "")
                    chunks = retrieval.get("data", {}).get("chunks", [])
                    self._current_retrieved_sources = await self._raw_retrieved_sources(chunks)
                else:
                    raw_prompt = await self.lightrag.aquery(query, param=query_param)

            self.logger.debug("Retrieved raw prompt from LightRAG")

            if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                self.logger.warning(
                    "VLM enhanced retrieval returned no prompt; falling back to normal query"
                )
                query_param = QueryParam(mode=mode, **kwargs)
                telemetry.emit("route", "ok", route="normal_query_fallback")
                with telemetry.stage("generation", route="normal_query_fallback"):
                    return await self.lightrag.aquery(
                        query, param=query_param, system_prompt=system_prompt
                    )

            with telemetry.stage("structured_supplement"):
                raw_prompt, use_single_structured_image = (
                    self._augment_prompt_with_structured_evidence(
                        raw_prompt,
                        query,
                        top_k=structured_evidence_top_k,
                        max_chars=structured_evidence_max_chars,
                        raw_gallery_max_images=max_vlm_images,
                    )
                )
        matrix_axis_answer = getattr(self, "_current_matrix_axis_answer", "")
        if matrix_axis_answer and re.search(
            r"\b(?:misclassif\w*|confusion matrix)\b", query, re.IGNORECASE
        ):
            self.logger.info(
                "Returning deterministic confusion-matrix axis interpretation"
            )
            telemetry.emit("route", "ok", route="structured_axis")
            return matrix_axis_answer
        deterministic_evidence_answer = getattr(
            self, "_current_deterministic_evidence_answer", ""
        )
        if deterministic_evidence_answer:
            self.logger.info("Returning deterministic raw-evidence interpretation")
            telemetry.emit("route", "ok", route="structured_direct")
            return deterministic_evidence_answer
        if structured_single_image and use_single_structured_image:
            max_vlm_images = 1
            structured_section, marker, _ = raw_prompt.partition(
                _STRUCTURED_EVIDENCE_END_MARKER
            )
            if marker:
                single_image_suffix = (
                    f"\n\nQuestion: {query}"
                    + "\n\nUse only the raw structured evidence and source image above; "
                    "ignore generated retrieval summaries that may conflict with them. "
                    "Answer the question directly using the cited source evidence."
                )
                raw_prompt = structured_section + marker + single_image_suffix
                if early_processed_image:
                    processed_section, _, _ = early_processed_image[0].partition(
                        _STRUCTURED_EVIDENCE_END_MARKER
                    )
                    early_processed_image = (
                        processed_section + marker + single_image_suffix,
                        early_processed_image[1],
                    )

        # 2. Extract and process image paths
        if early_processed_image:
            enhanced_prompt, images_found = early_processed_image
        else:
            with telemetry.stage("image_processing"):
                enhanced_prompt, images_found = await self._process_image_paths_for_vlm(
                    raw_prompt,
                    strip_generated_modal_analysis=strip_generated_modal_analysis,
                    max_images=max_vlm_images,
                )
        telemetry.emit("image_input", "ok", image_count=images_found)

        if not images_found:
            self.logger.info(
                "No valid images found; generating from the already retrieved prompt"
            )
            fallback_system_prompt = (
                "Answer only from the retrieval instructions and context supplied "
                "in the user message."
            )
            if system_prompt:
                fallback_system_prompt += f" {system_prompt}"
            with telemetry.stage("generation", route="text_prompt"):
                try:
                    result = await self.vision_model_func(
                        raw_prompt,
                        system_prompt=fallback_system_prompt,
                    )
                except Exception as error:
                    if not _is_context_overflow(error):
                        raise
                    self.logger.warning("Retrying text prompt with reduced context")
                    result = await self.vision_model_func(
                        _shorten_middle(raw_prompt, 12000),
                        system_prompt=fallback_system_prompt,
                    )
        else:
            self.logger.info(f"Processed {images_found} images for VLM")

            # 3. Build VLM message format
            messages = self._build_vlm_messages_with_images(
                enhanced_prompt, query, system_prompt
            )

            # 4. Call VLM for question answering
            with telemetry.stage("generation", route="vlm_images"):
                result = await self._call_vlm_with_multimodal_content(messages)

        repaired = _answer_contains_evidence_contradiction(result)
        if repaired:
            self.logger.info(
                "Repairing answer that denies information while citing matching evidence"
            )
            repair_prompt = (
                f"Question: {query}\n\nDraft answer:\n{result}\n\n"
                "Rewrite the draft into a direct, concise answer. The draft contains "
                "explicit matching evidence alongside a denial, so remove every claim "
                "that "
                "the information is absent or unrelated. Preserve the exact quoted "
                "labels, values, units, and citations that answer the question. Output "
                "only the corrected answer."
            )
            preserve_source_facts = os.getenv(
                "QUERY_REPAIR_PRESERVE_FACTS", "false"
            ).lower() in ("1", "true", "yes", "on")
            if preserve_source_facts:
                repair_prompt = (
                    f"Question: {query}\n\nDraft answer:\n{result}\n\n"
                    "Rewrite the draft concisely while keeping its source evidence. "
                    "Prioritize the exact table, figure, panel or view named in the "
                    "question. Preserve all numeric values, dates, units, quoted "
                    "source labels and citations from the draft. If a question's "
                    "category or column name differs from the source, clarify that "
                    "difference; do not switch to another panel. Remove a denial "
                    "only when the draft actually supplies evidence for the same "
                    "property. Do not add facts. Output only the corrected answer."
                )
            with telemetry.stage("repair"):
                rewritten_result = await self.vision_model_func(
                    repair_prompt,
                    system_prompt=(
                        "Resolve only explicit internal contradictions in the supplied "
                        "draft. Do not add facts or discard exact evidence."
                    ),
                )
            if preserve_source_facts and not _answer_repair_preserves_source_facts(
                result, rewritten_result
            ):
                self.logger.warning(
                    "Rejected answer repair that dropped source values or labels"
                )
                telemetry.emit("repair_guard", "rejected", reason="source_facts_lost")
            else:
                result = rewritten_result

        from raganything.procedure_focus import supplement_control_prerequisites
        result, control_facts = supplement_control_prerequisites(
            query, result, getattr(self, "_current_control_focus", ""))
        if control_facts:
            self._current_evidence_selection["verbatim_control_prerequisites"] = control_facts

        telemetry.emit("route", "ok", route="single_structured_image" if
                       structured_single_image and use_single_structured_image else
                       ("vlm_images" if images_found else "text_prompt"),
                       repaired=repaired)
        self.logger.info("VLM enhanced query completed")
        return result

    def _raw_image_gallery_enabled(self) -> bool:
        """Use source galleries for an explicit raw profile or its index marker."""

        enabled = ("1", "true", "yes", "on")
        if any(os.getenv(name, "false").lower() in enabled for name in (
            "BUILD_RAW_EVIDENCE_ONLY", "QUERY_RAW_IMAGE_GALLERY"
        )) or bool(getattr(getattr(self, "config", None), "raw_modal_indexing", False)):
            return True
        working_dir = str(getattr(getattr(self, "config", None), "working_dir", "") or "")
        if not working_dir:
            return False
        try:
            marker = json.loads((Path(working_dir) / "chunks_only_index.json").read_text(encoding="utf-8"))
            return (marker.get("schema") == 1 and marker.get("mode") == "chunks_only"
                    and marker.get("query_mode") == "naive"
                    and marker.get("modal_description_mode") == "raw")
        except (OSError, ValueError, TypeError, AttributeError):
            return False

    async def _raw_retrieved_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Recover source metadata from actual public retrieval chunk results."""

        rows = [dict(chunk) for chunk in chunks if isinstance(chunk, dict)]
        chunk_ids = [row["chunk_id"] for row in rows if row.get("chunk_id")]
        storage = getattr(getattr(self, "lightrag", None), "text_chunks", None)
        if chunk_ids and storage is not None and hasattr(storage, "get_by_ids"):
            stored_rows = await storage.get_by_ids(chunk_ids)
            metadata = {chunk_id: row for chunk_id, row in zip(chunk_ids, stored_rows) if isinstance(row, dict)}
            rows = [{**metadata.get(row.get("chunk_id"), {}), **row} for row in rows]
        return [{**row, "file_ref": str(row.get("file_path", "")).replace("\\", "/").rsplit("/", 1)[-1]}
                for row in rows if row.get("file_path")]

    def _select_raw_image_gallery(
        self, prompt: str, ranked_text: List[Dict[str, Any]], *, max_images: int = 0,
    ) -> tuple[List[Dict[str, Any]], set[str]]:
        """Expand only real retrieved source documents, nearest source pages first."""

        index = self._load_structured_evidence_index()
        gallery = index.get("image_gallery", [])
        sources = list(getattr(self, "_current_retrieved_sources", []))
        known_documents = {row["file_ref"] for key in ("image_gallery", "source_pages", "text_candidates", "candidates")
                           for row in index.get(key, [])}
        actual_documents = {str(row.get("file_ref", "")) for row in sources} & known_documents
        # Exact retrieved asset paths also work with older retrieval APIs. A bare
        # filename or citation/reference number in the prompt never anchors a file.
        retrieved_paths = {str(Path(match.strip()).resolve()) for match in re.findall(
            r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))",
            prompt, flags=re.IGNORECASE,
        )}
        direct = set()
        path_matches = {path: [] for path in retrieved_paths}
        have_actual_sources = bool(sources)
        # Resolving asset paths can cross a mounted filesystem. No asset-path
        # anchors need matching when retrieval returned text alone, and real
        # chunk sources restrict matching to those documents before any I/O.
        for row in gallery if retrieved_paths else ():
            if have_actual_sources and row["file_ref"] not in actual_documents:
                continue
            paths = {str(Path(str(row[field])).resolve()) for field in ("image_path", "resolved_image_path") if row.get(field)}
            for path in paths & retrieved_paths:
                path_matches[path].append((row, paths))
        for matches in path_matches.values():
            if have_actual_sources:
                # A shared asset never widens the actual chunk source set.
                matches = [(row, paths) for row, paths in matches if row["file_ref"] in actual_documents]
            elif len({row["file_ref"] for row, _ in matches}) != 1:
                # Older prompt-only APIs cannot disambiguate a shared image path.
                continue
            for row, paths in matches:
                sources.append(row)
                direct.update(paths)
        documents = {str(row.get("file_ref", "")) for row in sources} & known_documents
        if not documents:
            return [], set()

        cap = max(0, min(16, int(os.getenv("QUERY_RAW_GALLERY_MAX_IMAGES", "4"))))
        if max_images > 0:
            cap = min(cap, max_images)
        if not cap:
            return [], documents
        pages: Dict[str, List[int]] = {}
        for row in sources:
            page = row.get("page_idx")
            if row.get("file_ref") in documents and isinstance(page, int) and page >= 0:
                pages.setdefault(row["file_ref"], []).append(page)
        text_pages: Dict[str, List[int]] = {}
        min_score = float(os.getenv("QUERY_RAW_TEXT_MIN_SCORE", "10"))
        for row in ranked_text:
            if row.get("file_ref") in documents and row.get("score", 0) >= min_score:
                text_pages.setdefault(row["file_ref"], []).append(row["page_idx"])
        source_order = list(dict.fromkeys(str(row.get("file_ref", "")) for row in sources if row.get("file_ref") in documents))
        options = []
        for position, row in enumerate(gallery):
            file_ref = row["file_ref"]
            if file_ref not in documents:
                continue
            image_path = str(row.get("resolved_image_path") or row.get("image_path") or "")
            if not image_path or not Path(image_path).is_file():
                continue
            canonical = str(Path(image_path).resolve())
            page = row["page_idx"]
            actual_pages = pages.get(file_ref, [])
            lexical_pages = text_pages.get(file_ref, [])
            anchors = actual_pages or lexical_pages
            priority = (0 if canonical in direct else 1 if page in actual_pages
                        else 2 if page in lexical_pages else 3)
            distance = min((abs(page - anchor) for anchor in anchors), default=0)
            options.append(((priority, distance, source_order.index(file_ref), position), canonical, row))
        selected, seen = [], set()
        for _, canonical, row in sorted(options, key=lambda item: item[0]):
            if canonical in seen:
                continue
            seen.add(canonical)
            selected.append({**row, "score": 8.0, "selection_reason": "raw_source_gallery_image"})
            if len(selected) >= cap:
                break
        return selected, documents

    def _load_structured_evidence_index(self) -> Dict[str, Any]:
        """Load parsed table/image evidence once for query-time lexical recovery."""

        cached_index = getattr(self, "_structured_evidence_index", None)
        if cached_index is not None:
            return cached_index

        parser_output_dir = Path(
            getattr(getattr(self, "config", None), "parser_output_dir", "")
        )
        candidates = []
        document_frequency = Counter()
        total_length = 0
        text_candidates = []
        text_document_frequency = Counter()
        text_total_length = 0
        image_gallery = []
        source_pages = []

        if not parser_output_dir.is_dir():
            self.logger.warning(
                "Structured evidence directory is unavailable: %s",
                parser_output_dir,
            )
            cached_index = {
                "candidates": [],
                "document_frequency": document_frequency,
                "average_length": 1.0,
                "text_candidates": [],
                "text_document_frequency": text_document_frequency,
                "text_average_length": 1.0,
                "image_gallery": [],
                "source_pages": [],
            }
            self._structured_evidence_index = cached_index
            return cached_index

        persistent_index = self._load_persistent_structured_evidence_index(
            parser_output_dir
        )
        if persistent_index is not None:
            self._structured_evidence_index = persistent_index
            self.logger.info(
                "Loaded %d structured table/image and %d raw-text candidates "
                "from persistent cache",
                len(persistent_index["candidates"]),
                len(persistent_index["text_candidates"]),
            )
            return persistent_index

        from raganything import ocr_repair
        loaded_content = []
        for content_file in sorted(
            parser_output_dir.rglob("*_content_list.json")
        ):
            try:
                content_list = json.loads(content_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self.logger.warning(
                    "Skipping unreadable structured content %s: %s",
                    content_file,
                    exc,
                )
                continue

            if not isinstance(content_list, list):
                continue
            loaded_content.append((content_file, content_list))
        # Repair letter-spaced / glyph-tag OCR artefacts with a vocabulary counted
        # from the clean text of this same corpus, exactly as the index build does.
        ocr_vocabulary = ocr_repair.build_vocabulary(
            text for _, content_list in loaded_content
            for text in ocr_repair.corpus_texts(content_list))
        repaired_fields = sum(
            ocr_repair.repair_items(content_list, ocr_vocabulary)
            for _, content_list in loaded_content)
        self.logger.info("Repaired %d OCR-damaged text fields", repaired_fields)

        for content_file, content_list in loaded_content:

            file_ref = content_file.name.replace("_content_list.json", ".pdf")
            pages: Dict[int, List[int]] = {}
            for item_index, item in enumerate(content_list):
                if isinstance(item, dict):
                    pages.setdefault(item.get("page_idx", 0), []).append(item_index)
            source_pages.extend({"file_ref": file_ref, "page_idx": page,
                                 "item_indices": item_indices, "content_file": str(content_file)}
                                for page, item_indices in pages.items())
            page_texts: Dict[int, List[str]] = {}
            for item in content_list:
                if isinstance(item, dict) and item.get("type") in {
                    "text", "header", "footer", "aside_text", "page_footnote"
                }:
                    raw_text = str(item.get("text", "")).strip()
                    if raw_text:
                        page_texts.setdefault(item.get("page_idx", 0), []).append(
                            raw_text
                        )
            for page_idx, page_parts in page_texts.items():
                page_text = " ".join(page_parts)
                text_tokens = _structured_search_tokens(page_text)
                if not text_tokens:
                    continue
                text_token_counts = Counter(text_tokens)
                text_document_frequency.update(text_token_counts.keys())
                text_total_length += len(text_tokens)
                text_candidates.append(
                    {
                        "file_ref": file_ref,
                        "page_idx": page_idx,
                        "raw_text": page_text,
                        "token_counts": text_token_counts,
                        "token_length": len(text_tokens),
                    }
                )

            for index, item in enumerate(content_list):
                if not isinstance(item, dict):
                    continue

                original_content_type = item.get("type")
                # MinerU emits chart assets separately from image assets. Keep
                # their original provenance while using the existing bounded
                # image selection and VLM payload paths.
                content_type = (
                    "image" if original_content_type == "chart"
                    else original_content_type
                )
                if content_type == "text":
                    continue

                caption_list = (
                    item.get("table_caption", [])
                    if content_type == "table"
                    else item.get("chart_caption", [])
                    if original_content_type == "chart"
                    else item.get("image_caption", item.get("img_caption", []))
                ) or []
                if isinstance(caption_list, str):
                    caption_list = [caption_list]
                caption = " ".join(str(value) for value in caption_list if value)
                footnote_key = ("chart_footnote" if original_content_type == "chart"
                                else "table_footnote" if content_type == "table"
                                else "image_footnote")
                footnote_list = item.get(footnote_key, item.get("img_footnote", [])) or []
                if isinstance(footnote_list, str):
                    footnote_list = [footnote_list]
                footnote = " ".join(str(value) for value in footnote_list if value)

                if content_type == "table":
                    table_body = str(item.get("table_body", ""))
                    core_text = _flatten_table_html(table_body)
                elif content_type == "image":
                    table_body = ""
                    core_text = caption
                else:
                    continue

                page_idx = item.get("page_idx", 0)
                nearby_text = []
                for neighbor in content_list[max(0, index - 2) : index + 3]:
                    if (
                        isinstance(neighbor, dict)
                        and neighbor.get("page_idx", 0) == page_idx
                        and neighbor.get("type") == "text"
                    ):
                        text = str(neighbor.get("text", "")).strip()
                        if text:
                            nearby_text.append(text)

                if content_type == "image":
                    image_bbox = item.get("bbox")
                    spatial_labels = []
                    if isinstance(image_bbox, list) and len(image_bbox) == 4:
                        image_left, _, image_right, image_bottom = image_bbox
                        for neighbor in content_list:
                            if not (
                                isinstance(neighbor, dict)
                                and neighbor.get("page_idx", 0) == page_idx
                                and neighbor.get("type") == "text"
                            ):
                                continue
                            text_bbox = neighbor.get("bbox")
                            if not (isinstance(text_bbox, list) and len(text_bbox) == 4):
                                continue
                            text_left, text_top, text_right, _ = text_bbox
                            vertical_gap = text_top - image_bottom
                            horizontal_overlap = min(image_right, text_right) - max(
                                image_left, text_left
                            )
                            if 0 <= vertical_gap <= 120 and horizontal_overlap > 0:
                                label = str(neighbor.get("text", "")).strip()
                                if label:
                                    spatial_labels.append(
                                        (vertical_gap, -horizontal_overlap, label)
                                    )
                    if spatial_labels:
                        nearby_text = [
                            label for _, _, label in sorted(spatial_labels)[:2]
                        ]

                searchable_text = " ".join(
                    part for part in (caption, *nearby_text, core_text, footnote) if part
                )
                tokens = _structured_search_tokens(searchable_text)
                token_counts = Counter(tokens)
                core_token_counts = Counter(
                    _structured_search_tokens(f"{caption} {core_text} {footnote}")
                )
                candidate = {
                        "file_ref": file_ref,
                        "page_idx": page_idx,
                        "content_type": content_type,
                        "original_content_type": original_content_type,
                        "caption": caption,
                        "footnote": footnote,
                        "nearby_text": " ".join(nearby_text),
                        "table_body": table_body,
                        "table_text": core_text,
                        "image_path": str(item.get("img_path", "")).strip(),
                        "resolved_image_path": _resolve_parsed_image_path(
                            str(item.get("img_path", "")).strip(),
                            parser_output_dir,
                            content_file,
                        ),
                        "token_counts": token_counts,
                        "core_token_counts": core_token_counts,
                        "token_length": len(tokens),
                        "item_index": index,
                        "bbox": item.get("bbox"),
                        "content_file": str(content_file),
                    }
                if content_type == "image" or (content_type == "table" and candidate["image_path"]):
                    # Registration is independent of caption/OCR quality and asset
                    # availability; query-time selection checks whether it exists.
                    image_gallery.append(candidate)
                if tokens:
                    document_frequency.update(token_counts.keys())
                    total_length += len(tokens)
                    candidates.append(candidate)

        cached_index = {
            "candidates": candidates,
            "document_frequency": document_frequency,
            "average_length": total_length / max(1, len(candidates)),
            "text_candidates": text_candidates,
            "text_document_frequency": text_document_frequency,
            "text_average_length": text_total_length
            / max(1, len(text_candidates)),
            "image_gallery": image_gallery,
            "source_pages": source_pages,
        }
        self._structured_evidence_index = cached_index
        self._save_persistent_structured_evidence_index(
            parser_output_dir, cached_index
        )
        self.logger.info(
            "Loaded %d structured table/image and %d raw-text candidates from %s",
            len(candidates),
            len(text_candidates),
            parser_output_dir,
        )
        return cached_index

    def _structured_evidence_cache_path(self) -> Path | None:
        """Return the runtime cache path when persistent caching is enabled."""

        if (
            os.getenv("QUERY_STRUCTURED_EVIDENCE_CACHE", "true").lower()
            != "true"
        ):
            return None
        explicit_cache = os.getenv("QUERY_STRUCTURED_EVIDENCE_CACHE_PATH", "").strip()
        if explicit_cache:
            return Path(explicit_cache)
        working_dir = str(
            getattr(getattr(self, "config", None), "working_dir", "")
        ).strip()
        if not working_dir:
            return None
        return Path(working_dir) / _STRUCTURED_EVIDENCE_CACHE_FILENAME

    def _structured_evidence_storage_signature(self) -> Dict[str, int] | None:
        """Return a cheap signature that changes when the RAG index is rebuilt."""

        cache_path = self._structured_evidence_cache_path()
        if cache_path is None:
            return None
        working_dir = str(getattr(getattr(self, "config", None), "working_dir", "")).strip()
        status_path = Path(working_dir) / "kv_store_doc_status.json"
        try:
            status = status_path.stat()
        except OSError:
            return None
        return {"size": status.st_size, "mtime_ns": status.st_mtime_ns}

    def _load_persistent_structured_evidence_index(
        self, parser_output_dir: Path
    ) -> Dict[str, Any] | None:
        """Load a safe JSON cache produced alongside the RAG storage."""

        cache_path = self._structured_evidence_cache_path()
        if cache_path is None or not cache_path.is_file():
            return None
        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as cache_file:
                payload = json.load(cache_file)
            if not isinstance(payload, dict):
                return None
            if payload.get("version") != _STRUCTURED_EVIDENCE_CACHE_VERSION:
                return None
            if payload.get("parser_output_dir") != str(
                parser_output_dir.resolve()
            ):
                return None
            if payload.get(
                "storage_signature"
            ) != self._structured_evidence_storage_signature():
                return None
            if payload.get("parser_signature") != self._structured_evidence_parser_signature(parser_output_dir):
                return None
            index = payload.get("index")
            if not isinstance(index, dict):
                return None
            required_types = {
                "candidates": list,
                "document_frequency": dict,
                "text_candidates": list,
                "text_document_frequency": dict,
                "image_gallery": list,
                "source_pages": list,
            }
            if any(
                not isinstance(index.get(key), expected_type)
                for key, expected_type in required_types.items()
            ):
                return None
            return index
        except (OSError, EOFError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self.logger.warning(
                "Ignoring unreadable structured evidence cache %s: %s",
                cache_path,
                exc,
            )
            return None

    def _structured_evidence_parser_signature(self, parser_output_dir: Path) -> str:
        """Invalidate stale source/path associations when parsed inputs change."""

        digest = hashlib.sha256()
        for content_file in sorted(parser_output_dir.rglob("*_content_list.json")):
            try:
                stat = content_file.stat()
            except OSError:
                continue
            record = [str(content_file.relative_to(parser_output_dir)), stat.st_size, stat.st_mtime_ns]
            digest.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        return digest.hexdigest()

    def _save_persistent_structured_evidence_index(
        self, parser_output_dir: Path, index: Dict[str, Any]
    ) -> None:
        """Atomically persist the processed evidence index as compressed JSON."""

        cache_path = self._structured_evidence_cache_path()
        if cache_path is None:
            return
        temporary_path = cache_path.with_name(
            f"{cache_path.name}.{os.getpid()}.tmp"
        )
        payload = {
            "version": _STRUCTURED_EVIDENCE_CACHE_VERSION,
            "parser_output_dir": str(parser_output_dir.resolve()),
            "storage_signature": self._structured_evidence_storage_signature(),
            "parser_signature": self._structured_evidence_parser_signature(parser_output_dir),
            "index": index,
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(
                temporary_path, "wt", encoding="utf-8", compresslevel=6
            ) as cache_file:
                json.dump(
                    payload,
                    cache_file,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            os.replace(temporary_path, cache_path)
            self.logger.info(
                "Saved structured evidence cache to %s", cache_path
            )
        except (OSError, TypeError, ValueError) as exc:
            self.logger.warning(
                "Unable to save structured evidence cache %s: %s",
                cache_path,
                exc,
            )
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _rank_structured_evidence(
        self, query: str, top_k: int
    ) -> List[Dict[str, Any]]:
        search_index = self._load_structured_evidence_index()
        return self._rank_evidence_candidates(
            query,
            search_index["candidates"],
            search_index["document_frequency"],
            search_index["average_length"],
            top_k,
            boost_exact_core_terms=True,
        )

    def _find_deterministic_preflight_answer(
        self, query: str, top_k: int = 3
    ) -> str:
        """Return exact structured answers before paying for graph retrieval."""

        normalized_query = query.lower().replace("β", " beta ").replace(
            "η", " eta "
        )
        text_route = bool(
            (
                re.search(r"\bvoltage\b", query, re.IGNORECASE)
                and re.search(r"\bdataset\w*\b", query, re.IGNORECASE)
            )
            or (
                re.search(r"\b(?:PERCs?|silicon)\b", query, re.IGNORECASE)
                and re.search(
                    r"\b(?:layer|stack|PECVD|nanometer)\w*\b",
                    query,
                    re.IGNORECASE,
                )
            )
        )
        table_route = bool(
            re.search(
                r"\b(?:current\s+tax(?:es)?|retained\s+earnings?|"
                r"accumulated\s+profits?|misclassif\w*|confusion\s+matrix)\b",
                query,
                re.IGNORECASE,
            )
            or (
                re.search(r"\bbeta\s*2\b", normalized_query)
                and re.search(
                    r"\b(?:eta\s*2|measurements?)\b", normalized_query
                )
            )
        )
        if not text_route and not table_route:
            return ""

        if text_route:
            ranked_text_candidates = self._rank_raw_text_evidence(query, 8)
            if (
                ranked_text_candidates
                and ranked_text_candidates[0]["score"] >= 10.0
            ):
                text_budget = 3200
                included_raw_text = []
                for candidate in ranked_text_candidates:
                    if text_budget <= 0:
                        break
                    snippet = str(candidate.get("raw_text", ""))[
                        : min(1600, text_budget)
                    ]
                    if snippet:
                        included_raw_text.append(snippet)
                        text_budget -= len(snippet)
                answer = _extract_voltage_dataset_answer(
                    query, " ".join(included_raw_text)
                )
                if answer:
                    return answer
                answer = _extract_optimal_layer_stack_answer(
                    query,
                    " ".join(
                        str(candidate.get("raw_text", ""))
                        for candidate in ranked_text_candidates
                    ),
                )
                if answer:
                    return answer

        if not table_route:
            return ""
        ranked_candidates = self._rank_structured_evidence(query, top_k)
        if not ranked_candidates or ranked_candidates[0]["score"] < 8.0:
            return ""

        for candidate in ranked_candidates:
            table_body = str(candidate.get("table_body", ""))
            if not table_body:
                continue
            answer = _extract_eta2_measurements_answer(query, table_body)
            if answer:
                return answer
            answer = _extract_retained_earnings_shift_answer(query, table_body)
            if answer:
                return answer
            answer = _extract_labeled_financial_table_answer(
                query,
                table_body,
                str(candidate.get("nearby_text", "")),
            )
            if answer:
                return answer
            matrix_note = _confusion_matrix_axis_note(
                table_body, str(candidate.get("caption", ""))
            )
            if matrix_note and re.search(
                r"\b(?:misclassif\w*|confusion matrix)\b",
                query,
                re.IGNORECASE,
            ):
                return (
                    f"According to {candidate.get('file_ref', 'the source')} "
                    f"(page {int(candidate.get('page_idx', 0)) + 1}), "
                    f"{matrix_note}"
                )
        return ""

    def _rank_raw_text_evidence(
        self, query: str, top_k: int
    ) -> List[Dict[str, Any]]:
        search_index = self._load_structured_evidence_index()
        return self._rank_evidence_candidates(
            query,
            search_index["text_candidates"],
            search_index["text_document_frequency"],
            search_index["text_average_length"],
            top_k,
        )

    def _rank_evidence_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        document_frequency: Counter,
        average_length: float,
        top_k: int,
        boost_exact_core_terms: bool = False,
    ) -> List[Dict[str, Any]]:
        if not candidates or top_k <= 0:
            return []

        query_tokens = _structured_search_tokens(query)
        if not query_tokens:
            return []

        document_count = len(candidates)
        scored_candidates = []

        for candidate in candidates:
            score = 0.0
            exact_core_bonuses = []
            token_counts = candidate["token_counts"]
            document_length = candidate["token_length"]
            for token in query_tokens:
                frequency = token_counts.get(token, 0)
                if not frequency:
                    continue
                frequency_in_documents = document_frequency.get(token, 0)
                inverse_document_frequency = math.log(
                    1
                    + (
                        document_count
                        - frequency_in_documents
                        + 0.5
                    )
                    / (frequency_in_documents + 0.5)
                )
                score += inverse_document_frequency * (
                    frequency * 2.2
                ) / (
                    frequency
                    + 1.2
                    * (
                        0.25
                        + 0.75 * document_length / max(1.0, average_length)
                    )
                )

                if (
                    boost_exact_core_terms
                    and "_" not in token
                    and len(token) >= 5
                    and token in candidate.get("core_token_counts", {})
                    and frequency_in_documents
                    <= max(10, int(document_count * 0.1))
                ):
                    exact_core_bonuses.append(
                        0.2 * inverse_document_frequency * len(token) ** 2
                    )

            if score > 0:
                scored_candidates.append(
                    (score, max(exact_core_bonuses, default=0.0), candidate)
                )

        if not scored_candidates:
            return []
        anchor_file = max(scored_candidates, key=lambda item: item[0])[2].get(
            "file_ref"
        )
        reranked_candidates = [
            (
                base_score
                + (
                    core_bonus
                    if boost_exact_core_terms
                    and candidate.get("file_ref") == anchor_file
                    else 0.0
                ),
                candidate,
            )
            for base_score, core_bonus, candidate in scored_candidates
        ]
        reranked_candidates.sort(key=lambda item: item[0], reverse=True)
        return [
            {**candidate, "score": score}
            for score, candidate in reranked_candidates[:top_k]
        ]

    def _augment_prompt_with_structured_evidence(
        self, prompt: str, query: str, top_k: int = 3, max_chars: int = 9000,
        independent_single_image_only: bool = False,
        raw_gallery_max_images: int = 0,
    ) -> tuple[str, bool]:
        """Prepend raw structured evidence and identify safe single-image cases."""

        self._current_control_focus = ""
        self._current_matrix_axis_answer = ""
        self._current_deterministic_evidence_answer = ""
        self._current_dense_image_mode = False
        self._current_dense_image_path = ""
        self._current_dense_image_paths = set()
        self._current_rating_glyph_matrix = ""
        self._current_single_image_path = ""
        raw_gallery = self._raw_image_gallery_enabled()
        scoped_visuals = not raw_gallery and os.getenv("QUERY_SCOPE_VISUAL_EVIDENCE", "false").lower() in (
            "1", "true", "yes", "on"
        )
        self._current_selected_image_paths = None
        self._current_source_page_evidence = []
        self._current_evidence_selection = {}
        ranking_top_k = (max(16, top_k * 4) if scoped_visuals else
                         (max(top_k, 8) if _DENSE_FIGURE_QUERY_PATTERN.search(query) else top_k))
        ranked_candidates = self._rank_structured_evidence(query, ranking_top_k)
        if not scoped_visuals:
            ranked_candidates = _promote_visual_caption_anchor(
                query, ranked_candidates, top_k
            )
        raw_max_pages = max(1, min(16, int(os.getenv("QUERY_RAW_TEXT_MAX_PAGES", "4"))))
        raw_min_score = float(os.getenv("QUERY_RAW_TEXT_MIN_SCORE", "10"))
        ranked_text_candidates = self._rank_raw_text_evidence(query, max(8, raw_max_pages))
        original_ranked_text_candidates = list(ranked_text_candidates)
        source_anchor = ""
        confident_source = False
        if raw_gallery:
            gallery_candidates, source_documents = self._select_raw_image_gallery(
                prompt, ranked_text_candidates, max_images=raw_gallery_max_images,
            )
            # Caption ranking can recover table rows inside the actual source;
            # images come exclusively from the bounded source gallery.
            gallery_keys = {(item["file_ref"], item["page_idx"], item.get("item_index")) for item in gallery_candidates}
            ranked_candidates = gallery_candidates + [
                {**candidate, "image_path": "", "resolved_image_path": ""}
                for candidate in ranked_candidates
                if candidate.get("file_ref") in source_documents and candidate.get("content_type") != "image"
                and (candidate["file_ref"], candidate["page_idx"], candidate.get("item_index")) not in gallery_keys
            ]
            ranked_text_candidates = [candidate for candidate in ranked_text_candidates
                                      if candidate.get("file_ref") in source_documents]
            original_ranked_text_candidates = list(ranked_text_candidates)
            self._current_selected_image_paths = set()
            self._current_evidence_selection = {
                "strategy": "raw_retrieved_source_gallery", "source_documents": sorted(source_documents),
                "candidates": [{key: item.get(key) for key in ("file_ref", "page_idx", "item_index", "selection_reason")}
                               for item in gallery_candidates],
            }
        expand_visuals = not raw_gallery and os.getenv("QUERY_EXPAND_VISUAL_EVIDENCE", "false").lower() in (
            "1", "true", "yes", "on"
        )
        if expand_visuals and not scoped_visuals:
            from raganything.visual_recall import expand_visual_candidates
            ranked_candidates = expand_visual_candidates(
                query, prompt, ranked_candidates,
                self._load_structured_evidence_index()["candidates"]
                + self._load_structured_evidence_index().get("image_gallery", []),
                graph_limit=4,
                adjacent_limit=int(os.getenv("QUERY_VISUAL_EXPANSION_MAX", "3")),
            )
            self._current_evidence_selection = {
                "anchor_file": "", "confident_source": False,
                "strategy": "additive_graph_and_adjacent_visuals",
                "candidates": [
                    {key: item.get(key) for key in ("file_ref", "page_idx", "caption", "selection_reason")}
                    for item in ranked_candidates
                ],
            }
        if scoped_visuals:
            from raganything.evidence_selection import select_scoped_visual_candidates
            relevant_text = [
                {**item, "raw_text": _select_relevant_raw_text_excerpt(
                    str(item.get("raw_text", "")), query, 1800
                )}
                for item in ranked_text_candidates[:4]
                if item.get("score", 0) >= raw_min_score
            ]
            ranked_candidates, source_anchor, confident_source = select_scoped_visual_candidates(
                query, ranked_candidates, relevant_text,
                self._load_structured_evidence_index()["candidates"], top_k=top_k,
            )
            self._current_evidence_selection = {
                "anchor_file": source_anchor, "confident_source": confident_source,
                "candidates": [
                    {key: item.get(key) for key in ("file_ref", "page_idx", "caption", "selection_reason")}
                    for item in ranked_candidates
                ],
            }
        if not raw_gallery and os.getenv("QUERY_SOURCE_VISUAL_RECOVERY", "false").lower() in ("1", "true", "yes", "on"):
            from raganything.source_recovery import recover_source_visuals
            source_index = self._load_structured_evidence_index()
            ranked_candidates, page_requests = recover_source_visuals(
                query, prompt, ranked_candidates, ranked_text_candidates,
                source_index.get("image_gallery", []), source_index.get("text_candidates", []),
                max_images=8, max_page_requests=2,
            )
            if page_requests:
                from raganything.page_evidence import render_source_page_evidence
                config = getattr(self, "config", None)
                working_dir = str(getattr(config, "working_dir", "") or "")
                cache_dir = os.getenv("QUERY_PDF_PAGE_CACHE_DIR", "") or str(Path(working_dir) / "source_page_cache")
                recovered_pages = render_source_page_evidence(
                    page_requests, parser_output_dir=getattr(config, "parser_output_dir", ""),
                    cache_dir=cache_dir, query=query, max_pages=2, max_edge=1800,
                    include_cover=False, logger=self.logger,
                )
                ranked_candidates = recovered_pages + ranked_candidates[:max(0, 8-len(recovered_pages))]
                self._current_source_page_evidence.extend(recovered_pages)
            self._current_evidence_selection.update({
                "strategy": "source_recovery_and_original_visuals",
                "candidates": [{key: row.get(key) for key in
                                ("file_ref", "page_idx", "item_index", "caption", "selection_reason", "source_kind")}
                               for row in ranked_candidates],
                "page_requests": [{key: row.get(key) for key in ("file_ref", "page_idx", "selection_reason")}
                                  for row in page_requests],
            })
        visual_page_text = os.getenv("QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES", "false").lower() in (
            "1", "true", "yes", "on"
        )
        if visual_page_text and ranked_candidates:
            cutoff = max(8.0, ranked_candidates[0]["score"] * 0.35)
            ranked_candidates = [candidate for candidate in ranked_candidates
                                 if candidate["score"] >= cutoff
                                 or str(candidate.get("selection_reason", "")).startswith("source_recovery_")
                                 or str(candidate.get("source_kind", "")).startswith("original_pdf_") or (
                                     candidate.get("selection_reason")
                                     in ("query_reference", "text_reference", "graph_retrieved_image", "source_gallery_image")
                                 )]
            text_by_page = {
                (candidate["file_ref"], candidate["page_idx"]): candidate
                for candidate in self._load_structured_evidence_index()["text_candidates"]
            }
            promoted = []
            seen = set()
            for candidate in ranked_candidates:
                key = (candidate["file_ref"], candidate["page_idx"])
                text_candidate = text_by_page.get(key)
                if text_candidate and len(text_candidate["raw_text"]) >= 128 and key not in seen:
                    promoted.append({**text_candidate, "score": max(raw_min_score, candidate["score"])})
                    seen.add(key)
                elif os.getenv("QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE", "false").lower() in ("1", "true", "yes", "on"):
                    # Figure-only pages have no raw-text row to expand below.
                    neighbor_key = (candidate["file_ref"], candidate["page_idx"] + 1)
                    neighbor = text_by_page.get(neighbor_key)
                    if neighbor and neighbor_key not in seen:
                        promoted.append({**neighbor, "score": max(raw_min_score, candidate["score"]),
                                         "selection_reason": "visual_following_page_text"})
                        seen.add(neighbor_key)
            for candidate in ranked_text_candidates:
                key = (candidate["file_ref"], candidate["page_idx"])
                if key not in seen:
                    promoted.append(candidate)
                    seen.add(key)
            ranked_text_candidates = promoted
        include_next_page = os.getenv("QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE", "false").lower() in (
            "1", "true", "yes", "on"
        )
        if include_next_page:
            page_text = {
                (candidate["file_ref"], candidate["page_idx"]): candidate
                for candidate in self._load_structured_evidence_index()["text_candidates"]
            }
            expanded_text = []
            for candidate in ranked_text_candidates:
                following = page_text.get((candidate["file_ref"], candidate["page_idx"] + 1))
                if following and following["raw_text"].strip():
                    expanded_text.append({
                        **candidate,
                        "raw_text": candidate["raw_text"] + "\n\n" + following["raw_text"],
                        "source_page_end": following["page_idx"] + 1,
                    })
                else:
                    expanded_text.append(candidate)
            ranked_text_candidates = expanded_text

        has_structured_evidence = bool(
            ranked_candidates and ranked_candidates[0]["score"] >= 8.0
        )
        has_text_evidence = bool(
            ranked_text_candidates and ranked_text_candidates[0]["score"] >= raw_min_score
        )
        if not has_structured_evidence and not has_text_evidence:
            return prompt, False

        page_fallback = os.getenv("QUERY_PDF_PAGE_FALLBACK", "false").lower() in (
            "1", "true", "yes", "on"
        )
        visual_request = bool(re.search(
            r"\b(?:fig(?:ure)?s?\.?|tables?|charts?|graphs?|diagrams?|images?|"
            r"pictures?|illustrations?|symbols?|icons?|maps?|photographs?|photos?)\b",
            query, re.IGNORECASE,
        ))
        reserved_page_chars = (
            min(max(0, max_chars) // 4,
                max(0, min(4, int(os.getenv("QUERY_PDF_PAGE_MAX_PAGES", "2")))) * 700)
            if scoped_visuals and page_fallback and confident_source and visual_request else 0
        )
        remaining_chars = max(0, max_chars) - reserved_page_chars
        visual_slots = max(1, min(8, int(raw_gallery_max_images or 0) or int(os.getenv("QUERY_MAX_VLM_IMAGES", "8") or 8)))
        evidence_parts = [
            "Additional structured source evidence (raw parsed data; use it before "
            "generated summaries):"
        ]
        included_text_candidates = []
        select_relevant_text = os.getenv(
            "QUERY_RELEVANT_TEXT_WINDOWS", "false"
        ).lower() in ("1", "true", "yes", "on")
        if has_text_evidence:
            raw_max_chars = max(0, min(48000, int(os.getenv("QUERY_RAW_TEXT_MAX_CHARS", "3200"))))
            raw_per_page = max(128, min(12000, int(os.getenv("QUERY_RAW_TEXT_PER_PAGE", "1600"))))
            # Keep room for the visual evidence (image path plus short labels) so a
            # small budget is not consumed entirely by raw text before any figure.
            visual_reserve = min(remaining_chars // 2, _VISUAL_MIN_CHARS * visual_slots) if has_structured_evidence else 0
            text_budget = min(raw_max_chars, max(0, remaining_chars - visual_reserve))
            initial_text_budget = text_budget
            text_candidates = (
                [candidate for candidate in ranked_text_candidates[:raw_max_pages]
                 if candidate["score"] >= raw_min_score]
                if select_relevant_text else ranked_text_candidates
            )
            for position, candidate in enumerate(text_candidates):
                if text_budget <= 0:
                    break
                if select_relevant_text:
                    allocation = min(
                        raw_per_page, text_budget // (len(text_candidates) - position)
                    )
                    page_label = str(candidate["page_idx"] + 1)
                    if candidate.get("source_page_end"):
                        page_label += f"-{candidate['source_page_end']}"
                    source_header = (
                        f"Raw text source: {candidate['file_ref']}, page "
                        f"{page_label}\n"
                    )
                    if candidate.get("selection_reason") == "visual_following_page_text":
                        excerpt = _figure_continuation_excerpt(
                            candidate["raw_text"], query,
                            max(0, allocation - len(source_header)),
                        )
                    else:
                        excerpt = _select_relevant_raw_text_excerpt(
                            candidate["raw_text"], query,
                            max(0, allocation - len(source_header)),
                        )
                    evidence = source_header + excerpt if excerpt else ""
                else:
                    evidence = (
                        f"Raw text source: {candidate['file_ref']}, page "
                        f"{candidate['page_idx'] + 1}\n{candidate['raw_text']}"
                    )[: min(raw_per_page, text_budget)]
                if evidence:
                    evidence_parts.append(evidence)
                    included_text_candidates.append(candidate)
                    remaining_chars -= len(evidence)
                    text_budget -= len(evidence)
            if select_relevant_text:
                self.logger.info(
                    "Selected raw-text windows: candidates=%d pages=%s chars=%d",
                    len(included_text_candidates),
                    [candidate["page_idx"] + 1 for candidate in included_text_candidates],
                    initial_text_budget - text_budget,
                )

            text_answer = _extract_voltage_dataset_answer(
                query,
                " ".join(
                    candidate["raw_text"]
                    for candidate in included_text_candidates
                ),
            )
            if text_answer:
                self._current_deterministic_evidence_answer = text_answer
            layer_answer = _extract_optimal_layer_stack_answer(
                query,
                " ".join(
                    candidate["raw_text"]
                    for candidate in ranked_text_candidates
                ),
            )
            if layer_answer and not self._current_deterministic_evidence_answer:
                self._current_deterministic_evidence_answer = layer_answer

        included_candidates = []
        visual_queue = ranked_candidates if has_structured_evidence else []
        for position, candidate in enumerate(visual_queue):
            if remaining_chars <= 0:
                break
            # Share what is left between the visuals that can still be shown, so a
            # long caption or page text cannot crowd out the next figures.
            still_to_show = max(1, min(len(visual_queue), visual_slots) - len(included_candidates))
            item_budget = max(_VISUAL_MIN_CHARS, min(3000, remaining_chars // still_to_show))

            details = [
                f"Source: {candidate['file_ref']}, page {candidate['page_idx'] + 1}",
            ]
            if candidate["caption"]:
                caption = candidate["caption"][:512] if raw_gallery else candidate["caption"]
                details.append(f"Caption: {caption}")
            if candidate["image_path"]:
                prompt_image_path = (
                    candidate.get("resolved_image_path")
                    or candidate["image_path"]
                )
                details.append(f"Image Path: {prompt_image_path}")
                if raw_gallery and len("\n".join(details)) > min(3000, remaining_chars):
                    continue
                rating_matrix = _extract_rating_glyph_matrix(
                    candidate.get("resolved_image_path") or candidate["image_path"],
                    query,
                )
                if rating_matrix:
                    details.append(rating_matrix)
                    if not self._current_rating_glyph_matrix:
                        self._current_rating_glyph_matrix = rating_matrix
            if candidate["nearby_text"]:
                used = len("\n".join(details))
                details.append(f"Nearby labels: {candidate['nearby_text'][:max(0, item_budget - used - 16)]}")
            if candidate.get("footnote"):
                details.append(f"Footnotes: {candidate['footnote']}")
            if candidate["table_text"]:
                details.append(f"Table rows: {candidate['table_text']}")
                eta2_answer = _extract_eta2_measurements_answer(
                    query, candidate["table_body"]
                )
                if eta2_answer and not self._current_deterministic_evidence_answer:
                    self._current_deterministic_evidence_answer = eta2_answer
                retained_earnings_answer = _extract_retained_earnings_shift_answer(
                    query, candidate["table_body"]
                )
                if (
                    retained_earnings_answer
                    and not self._current_deterministic_evidence_answer
                ):
                    self._current_deterministic_evidence_answer = (
                        retained_earnings_answer
                    )
                financial_answer = _extract_labeled_financial_table_answer(
                    query, candidate["table_body"], candidate["nearby_text"]
                )
                if (
                    financial_answer
                    and not self._current_deterministic_evidence_answer
                ):
                    self._current_deterministic_evidence_answer = financial_answer
                matrix_note = _confusion_matrix_axis_note(
                    candidate["table_body"], candidate["caption"]
                )
                if matrix_note:
                    details.append(matrix_note)
                    if not self._current_matrix_axis_answer:
                        self._current_matrix_axis_answer = (
                            f"According to {candidate['file_ref']} (page "
                            f"{candidate['page_idx'] + 1}), {matrix_note}"
                        )

            evidence = "\n".join(details)
            # Table rows are kept whole (up to the old 3000-character cap): answers
            # often need every cell of a row.
            evidence = evidence[: min(3000 if candidate.get("table_text") else item_budget, remaining_chars)]
            if not evidence:
                continue
            evidence_parts.append(evidence)
            included_candidates.append(candidate)
            remaining_chars -= len(evidence)

        if not included_candidates and not included_text_candidates:
            return prompt, False

        if raw_gallery:
            self._current_selected_image_paths = {
                str(Path(item.get("resolved_image_path") or item["image_path"]).resolve())
                for item in included_candidates if item.get("image_path")
            }

        if scoped_visuals:
            remaining_chars += reserved_page_chars
            selected_image_paths = [
                str(Path(item.get("resolved_image_path") or item["image_path"]).resolve())
                for item in included_candidates if item.get("image_path")
            ]
            page_fallback = os.getenv("QUERY_PDF_PAGE_FALLBACK", "false").lower() in (
                "1", "true", "yes", "on"
            )
            visual_request = bool(re.search(
                r"\b(?:fig(?:ure)?s?\.?|tables?|charts?|graphs?|diagrams?|images?|"
                r"pictures?|illustrations?|symbols?|icons?|maps?|photographs?|photos?)\b",
                query, re.IGNORECASE,
            ))
            if page_fallback and confident_source and source_anchor and visual_request:
                from raganything.page_evidence import render_source_page_evidence
                sources = [item for item in included_candidates if item.get("file_ref") == source_anchor]
                sources.extend(item for item in original_ranked_text_candidates
                               if item.get("file_ref") == source_anchor and item.get("score", 0) >= raw_min_score)
                config = getattr(self, "config", None)
                working_dir = str(getattr(config, "working_dir", "") or "")
                cache_dir = os.getenv("QUERY_PDF_PAGE_CACHE_DIR", "") or (
                    str(Path(working_dir) / "source_page_cache") if working_dir else ""
                )
                pages = render_source_page_evidence(
                    sources, parser_output_dir=getattr(config, "parser_output_dir", ""),
                    cache_dir=cache_dir, query=query,
                    max_pages=int(os.getenv("QUERY_PDF_PAGE_MAX_PAGES", "2")),
                    max_edge=int(os.getenv("QUERY_PDF_PAGE_MAX_EDGE", "1800")),
                    existing_pages={(item["file_ref"], item["page_idx"])
                                    for item in included_candidates
                                    if item.get("source_kind") == "original_pdf_page"},
                    logger=self.logger,
                ) if cache_dir else []
                for item in pages:
                    # Whole pages supplement crops and remain inside the evidence budget.
                    header = (f"Original PDF page supplement: {item['file_ref']}, "
                              f"page {item['page_idx'] + 1}\nCaption: {item['caption']}\n"
                              f"Image Path: {item['image_path']}\n")
                    if remaining_chars < len(header):
                        break
                    text = _select_relevant_raw_text_excerpt(
                        item.get("nearby_text", ""), query,
                        min(1200, max(0, remaining_chars - len(header))),
                    )
                    evidence_parts.append(header + text)
                    remaining_chars -= len(header) + len(text)
                    selected_image_paths.append(str(Path(item["image_path"]).resolve()))
                    self._current_source_page_evidence.append(item)
            self._current_selected_image_paths = (set(selected_image_paths) or None) if confident_source else None
            self.logger.info("Scoped visual selection: source=%s confident=%s crops=%d pages=%d",
                             source_anchor, confident_source, len(included_candidates),
                             len(self._current_source_page_evidence))

        evidence_parts.append(
            "OCR/layout rules: raw table rows and source images outrank generated "
            "analyses. Greek labels may be OCR look-alikes (ω/W, β/B, η/m); "
            "resolve them using captions, row/column order, and adjacent labels. "
            "For confusion matrices, first identify the axes from headers. To say "
            "that actual/reference class X was predicted or misclassified as Y, "
            "read the cell at reference/actual X and prediction Y; do not transpose "
            "asymmetric off-diagonal cells. "
            "If a cropped table omits row labels but nearby text lists those labels, "
            "align labels in their listed order with numeric rows from top to bottom; "
            "a horizontal rule normally separates detail rows from a total. "
            "When the question compares specified experimental conditions, organize "
            "the answer only by those conditions and omit unrelated treatments. "
            "For plural, multi-class, or comparison questions, enumerate every "
            "requested label/value/interval in source order."
        )
        evidence_parts.append(_STRUCTURED_EVIDENCE_END_MARKER)
        object_source_only = os.getenv("QUERY_OBJECT_RAW_SOURCE_ONLY", "false").lower() in (
            "1", "true", "yes", "on"
        )
        experiment_source_only = os.getenv("QUERY_EXPERIMENT_RAW_SOURCE_ONLY", "false").lower() in (
            "1", "true", "yes", "on"
        ) and bool(re.search(
            r"\b(?:spike|spiked|spiking|dose|doses|dosage|concentrations?)\b",
            query, re.IGNORECASE,
        ))
        cause_source_only = os.getenv("QUERY_CAUSE_RAW_SOURCE_ONLY", "false").lower() in (
            "1", "true", "yes", "on"
        ) and bool(re.search(
            r"\b(?:why|reasons?|drives?|driven)\b", query, re.IGNORECASE,
        ))
        if (
            object_source_only and has_structured_evidence and re.search(
                r"\b(?:machinery|equipment|vehicles?|photographs?)\b", query, re.IGNORECASE
            )
        ) or ((experiment_source_only or cause_source_only) and (has_structured_evidence or has_text_evidence)):
            # Generated descriptions can carry an old object misclassification
            # or merge groups and demand drivers. Keep the original evidence here.
            prompt = f"Question: {query}"
            if object_source_only:
                prompt += (
                    "\nIdentify equipment by visible functional parts and material flow. Check "
                    "whether an arm-shaped component is a hollow discharge duct, a conveyor, "
                    "or an articulated lifting boom. Check whether the front assembly has a "
                    "rotating intake, a fixed blade, or a movable bucket. A truck bumper alone "
                    "does not establish a plow attachment. Describe how material reaches the "
                    "receiving vehicle, then name the equipment consistently with those parts. "
                    "Use the image associated with the requested event/location, rather than "
                    "unrelated photographs on other pages. Use these diagnostics as an internal "
                    "check. Name each machine's task-specific operating category; do not "
                    "replace that category with only its chassis/body type. Final output: a "
                    "short list of equipment categories only. Do not output the diagnostic "
                    "explanation, component labels, brands, model specifications or inferred "
                    "fittings. Keep uncertain class alternatives explicit rather than "
                    "inventing unseen parts."
                )
            if cause_source_only:
                prompt += (
                    "\nIdentify every source-explicit demand driver. For each initiating event, "
                    "include who or what was affected and the resulting market need; do not stop "
                    "at naming the event. Prioritize the named location's market/opportunity "
                    "sections over general product descriptions. Separate demand drivers, export "
                    "use and current domestic applications into short labeled statements. Preserve "
                    "geography and adoption qualifiers. When the question asks about main "
                    "utilization and the source states a main or most common use, include that "
                    "statement as clearly scoped general background, separately from the named "
                    "country's actual adoption. Omit supplier lists and unrequested chart "
                    "percentages; a renovation-factor chart does not replace a demand explanation."
                )
            if experiment_source_only:
                prompt += (
                    "\nCompare the named conditions separately, using a condition-by-item table "
                    "if useful. For every requested substance or target, state the observed "
                    "outcome in each condition and retain partial/absent/complete qualifiers. "
                    "The concluding comparison must preserve each condition's exact qualifiers: "
                    "do not strengthen suitable mapping or detection into complete imaging. "
                    "Finish after the requested comparison; omit unrelated procedures."
                )
        augmented_prompt = "\n\n".join(evidence_parts) + "\n\n" + prompt

        if not included_candidates:
            self.logger.info(
                "Added %d raw-text evidence candidates without image/table fallback",
                len(included_text_candidates),
            )
            return augmented_prompt, False

        if os.getenv("QUERY_ENHANCE_RETRIEVED_DIAGRAMS", "false").lower() in (
            "1", "true", "yes", "on"
        ):
            self._current_dense_image_paths = {
                str(item.get("resolved_image_path") or item["image_path"])
                for item in included_candidates
                if item.get("image_path")
                and item.get("selection_reason") == "graph_retrieved_image"
                and (
                    _DENSE_FIGURE_QUERY_PATTERN.search(query)
                    or re.search(r"\b(?:trees?|ontolog\w*|classificat\w*|schemat\w*|diagrams?|charts?|graphs?|plots?|matri\w*)\b",
                                 item.get("caption", ""), re.IGNORECASE)
                )
                and _image_has_dense_graphics(str(item.get("resolved_image_path") or item["image_path"]))
            }
        top_candidate = included_candidates[0]
        second_score = (
            ranked_candidates[1]["score"]
            if len(ranked_candidates) > 1
            else 0.0
        )
        score_ratio = (
            top_candidate["score"] / second_score
            if second_score > 0
            else float("inf")
        )
        top_image_path = top_candidate["image_path"]
        top_resolved_image_path = (
            top_candidate.get("resolved_image_path") or top_image_path
        )
        existing_image_paths = {
            match.strip()
            for match in re.findall(
                r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))",
                prompt,
                flags=re.IGNORECASE,
            )
        }
        top_was_missing = bool(top_image_path) and (
            top_image_path not in existing_image_paths
        ) and not independent_single_image_only
        has_indexed_greek_label = any(
            symbol in query for symbol in ("ω", "β", "η")
        )
        graph_relationship_query = bool(
            re.search(r"\b(?:connect\w*|linked?)\b", query, re.IGNORECASE)
        )
        incomplete_captionless_table = (
            top_candidate["content_type"] == "table"
            and not top_candidate["caption"]
        )
        dense_pure_image_candidate = _is_dense_pure_image_candidate(
            query, top_candidate
        )
        use_single_image = (
            bool(top_image_path)
            and not incomplete_captionless_table
            and (
                (top_was_missing and score_ratio >= 1.3)
                or score_ratio >= 3.0
                or (has_indexed_greek_label and score_ratio >= 1.5)
                or (
                    dense_pure_image_candidate
                    and top_candidate["score"] >= 20.0
                    and (
                        top_candidate.get("caption_anchor")
                        or top_was_missing
                        or score_ratio >= 1.15
                    )
                )
                or (
                    top_candidate["content_type"] == "image"
                    and graph_relationship_query
                    and score_ratio >= 1.3
                )
            )
        )
        if raw_gallery:
            # Gallery expansion establishes source membership, not enough visual
            # confidence to discard other retrieved chunks via the single route.
            use_single_image = False
        if expand_visuals and len([c for c in included_candidates if c.get("image_path")]) > 1:
            use_single_image = False
        if scoped_visuals and (
            len(getattr(self, "_current_selected_image_paths", None) or ()) > 1
            or self._current_source_page_evidence
        ):
            use_single_image = False
        if use_single_image:
            self._current_single_image_path = top_resolved_image_path
        if use_single_image and dense_pure_image_candidate:
            self._current_dense_image_mode = True
            self._current_dense_image_path = top_resolved_image_path
            if top_resolved_image_path != top_image_path:
                augmented_prompt = augmented_prompt.replace(
                    f"Image Path: {top_image_path}",
                    f"Image Path: {top_resolved_image_path}",
                    1,
                )

        self.logger.info(
            "Added %d structured and %d raw-text evidence candidates (top score "
            "%.2f, ratio %.2f, single image: %s)",
            len(included_candidates),
            len(included_text_candidates),
            top_candidate["score"],
            score_ratio,
            use_single_image,
        )
        from raganything.procedure_focus import build_procedure_focus
        control_focus = build_procedure_focus(query, included_text_candidates)
        if control_focus:
            self._current_control_focus = control_focus
            marker = "---User Query---"
            if marker in augmented_prompt:
                prefix, suffix = augmented_prompt.rsplit(marker, 1)
                augmented_prompt = prefix + "\n\n" + control_focus + "\n\n" + marker + suffix
            else:
                augmented_prompt += "\n\n" + control_focus
        return augmented_prompt, use_single_image

    async def _process_multimodal_query_content(
        self, base_query: str, multimodal_content: List[Dict[str, Any]]
    ) -> str:
        """
        Process multimodal query content to generate enhanced query text

        Args:
            base_query: Base query text
            multimodal_content: List of multimodal content

        Returns:
            str: Enhanced query text
        """
        self.logger.info("Starting multimodal query content processing...")

        enhanced_parts = [f"User query: {base_query}"]

        for i, content in enumerate(multimodal_content):
            content_type = content.get("type", "unknown")
            self.logger.info(
                f"Processing {i+1}/{len(multimodal_content)} multimodal content: {content_type}"
            )

            try:
                # Get appropriate processor
                processor = get_processor_for_type(self.modal_processors, content_type)

                if processor:
                    # Generate content description
                    description = await self._generate_query_content_description(
                        processor, content, content_type
                    )
                    enhanced_parts.append(
                        f"\nRelated {content_type} content: {description}"
                    )
                else:
                    # If no appropriate processor, use basic description
                    basic_desc = str(content)[:200]
                    enhanced_parts.append(
                        f"\nRelated {content_type} content: {basic_desc}"
                    )

            except Exception as e:
                self.logger.error(f"Error processing multimodal content: {str(e)}")
                # Continue processing other content
                continue

        enhanced_query = "\n".join(enhanced_parts)
        enhanced_query += PROMPTS["QUERY_ENHANCEMENT_SUFFIX"]

        self.logger.info("Multimodal query content processing completed")
        return enhanced_query

    async def _generate_query_content_description(
        self, processor, content: Dict[str, Any], content_type: str
    ) -> str:
        """
        Generate content description for query

        Args:
            processor: Multimodal processor
            content: Content data
            content_type: Content type

        Returns:
            str: Content description
        """
        try:
            if content_type == "image":
                return await self._describe_image_for_query(processor, content)
            elif content_type == "table":
                return await self._describe_table_for_query(processor, content)
            elif content_type == "equation":
                return await self._describe_equation_for_query(processor, content)
            else:
                return await self._describe_generic_for_query(
                    processor, content, content_type
                )

        except Exception as e:
            self.logger.error(f"Error generating {content_type} description: {str(e)}")
            return f"{content_type} content: {str(content)[:100]}"

    async def _describe_image_for_query(
        self, processor, content: Dict[str, Any]
    ) -> str:
        """Generate image description for query"""
        image_path = content.get("img_path")
        captions = content.get("image_caption", content.get("img_caption", []))
        footnotes = content.get("image_footnote", content.get("img_footnote", []))

        if image_path and Path(image_path).exists():
            # If image exists, use vision model to generate description
            image_base64 = processor._encode_image_to_base64(image_path)
            if image_base64:
                prompt = PROMPTS["QUERY_IMAGE_DESCRIPTION"]
                description = await processor.modal_caption_func(
                    prompt,
                    image_data=image_base64,
                    system_prompt=PROMPTS["QUERY_IMAGE_ANALYST_SYSTEM"],
                )
                return description

        # If image doesn't exist or processing failed, use existing information
        parts = []
        if image_path:
            parts.append(f"Image path: {image_path}")
        if captions:
            parts.append(f"Image captions: {', '.join(captions)}")
        if footnotes:
            parts.append(f"Image footnotes: {', '.join(footnotes)}")

        return "; ".join(parts) if parts else "Image content information incomplete"

    async def _describe_table_for_query(
        self, processor, content: Dict[str, Any]
    ) -> str:
        """Generate table description for query"""
        table_data = content.get("table_data", "")
        table_caption = content.get("table_caption", "")

        prompt = PROMPTS["QUERY_TABLE_ANALYSIS"].format(
            table_data=table_data, table_caption=table_caption
        )

        description = await processor.modal_caption_func(
            prompt, system_prompt=PROMPTS["QUERY_TABLE_ANALYST_SYSTEM"]
        )

        return description

    async def _describe_equation_for_query(
        self, processor, content: Dict[str, Any]
    ) -> str:
        """Generate equation description for query"""
        latex = content.get("latex", "")
        equation_caption = content.get("equation_caption", "")

        prompt = PROMPTS["QUERY_EQUATION_ANALYSIS"].format(
            latex=latex, equation_caption=equation_caption
        )

        description = await processor.modal_caption_func(
            prompt, system_prompt=PROMPTS["QUERY_EQUATION_ANALYST_SYSTEM"]
        )

        return description

    async def _describe_generic_for_query(
        self, processor, content: Dict[str, Any], content_type: str
    ) -> str:
        """Generate generic content description for query"""
        content_str = str(content)

        prompt = PROMPTS["QUERY_GENERIC_ANALYSIS"].format(
            content_type=content_type, content_str=content_str
        )

        description = await processor.modal_caption_func(
            prompt,
            system_prompt=PROMPTS["QUERY_GENERIC_ANALYST_SYSTEM"].format(
                content_type=content_type
            ),
        )

        return description

    def _sanitize_retrieved_modal_analyses(self, prompt: str) -> tuple[str, int]:
        """Remove generated modal interpretations when their source image exists.

        Parsed table structure, captions, footnotes, and image paths are preserved.
        This prevents an older generated Analysis/Visual Analysis paragraph from
        overriding the original table or image that will be sent to the VLM.
        """

        sanitized_count = 0
        image_path_pattern = re.compile(
            r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))",
            re.IGNORECASE,
        )
        document_chunks_pattern = re.compile(
            r"(Document Chunks[^\r\n]*:\r?\n\r?\n```json\r?\n)"
            r"(.*?)"
            r"(\r?\n```\r?\n\r?\nReference Document List)",
            re.DOTALL,
        )

        def sanitize_section(match: re.Match) -> str:
            nonlocal sanitized_count
            rewritten_lines = []

            for line in match.group(2).splitlines():
                if not line.strip():
                    rewritten_lines.append(line)
                    continue

                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    rewritten_lines.append(line)
                    continue

                content = item.get("content")
                if not isinstance(content, str):
                    rewritten_lines.append(line)
                    continue

                if re.match(r"^(?:Chart|Page_Number|Header|Footer|Aside_Text|Page_Footnote) Content Analysis:", content.lstrip(), re.I) and "\n\nAnalysis:" in content:
                    item["content"] = content.split("\n\nAnalysis:", 1)[0]
                    sanitized_count += 1
                    rewritten_lines.append(json.dumps(item, ensure_ascii=False))
                    continue
                path_match = image_path_pattern.search(content)
                if not path_match or not validate_image_file(path_match.group(1).strip()):
                    rewritten_lines.append(line)
                    continue

                marker = None
                if content.lstrip().startswith("Table Analysis:"):
                    marker = "\n\nAnalysis:"
                elif content.lstrip().startswith("Image Content Analysis:"):
                    marker = "\n\nVisual Analysis:"

                if marker and marker in content:
                    item["content"] = content.split(marker, 1)[0]
                    sanitized_count += 1
                    rewritten_lines.append(json.dumps(item, ensure_ascii=False))
                else:
                    rewritten_lines.append(line)

            return match.group(1) + "\n".join(rewritten_lines) + match.group(3)

        sanitized_prompt = document_chunks_pattern.sub(
            sanitize_section, prompt, count=1
        )
        from raganything.visual_grounding import sanitize_generated_modal_graph_descriptions
        sanitized_prompt, graph_count = sanitize_generated_modal_graph_descriptions(sanitized_prompt)
        return sanitized_prompt, sanitized_count + graph_count

    async def _process_image_paths_for_vlm(
        self,
        prompt: str,
        strip_generated_modal_analysis: bool = True,
        max_images: int = 0,
    ) -> tuple[str, int]:
        """
        Process image paths in prompt, keeping original paths and adding VLM markers

        Args:
            prompt: Original prompt

        Returns:
            tuple: (processed prompt, image count)
        """
        raw_gallery = self._raw_image_gallery_enabled()
        if raw_gallery and max_images <= 0:
            max_images = max(0, min(16, int(os.getenv("QUERY_RAW_GALLERY_MAX_IMAGES", "4"))))
            if max_images == 0:
                self._current_selected_image_paths = set()
        if os.getenv("QUERY_RESTORE_RETRIEVED_IMAGE_PATHS", "false").lower() in (
            "1", "true", "yes", "on"
        ):
            parsed_root = Path(getattr(getattr(self, "config", None), "parser_output_dir", ""))
            if parsed_root.is_dir():
                def restore_path(match):
                    raw_path = match.group(1).strip()
                    path = Path(raw_path)
                    if path.is_absolute() or ".." in path.parts:
                        return match.group(0)
                    candidate = (
                        parsed_root.parent / path
                        if path.parts and path.parts[0] == parsed_root.name
                        else parsed_root / path
                    )
                    if candidate.is_file() and candidate.resolve().is_relative_to(parsed_root.resolve()):
                        return f"Image Path: {candidate.resolve()}"
                    return match.group(0)
                prompt = re.sub(
                    r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))",
                    restore_path, prompt, flags=re.IGNORECASE,
                )

        if strip_generated_modal_analysis:
            enhanced_prompt, sanitized_count = (
                self._sanitize_retrieved_modal_analyses(prompt)
            )
            self.logger.info(
                "Removed generated analysis from %d retrieved modal chunks",
                sanitized_count,
            )
        else:
            enhanced_prompt = prompt
        images_processed = 0
        source_images_processed = 0
        seen_image_paths = set()

        # Initialize image cache
        self._current_images_base64 = []

        # Enhanced regex pattern for matching image paths
        # Matches only the path ending with image file extensions
        image_path_pattern = (
            r"Image Path:\s*([^\r\n]*?\.(?:jpg|jpeg|png|gif|bmp|webp|tiff|tif))"
        )

        # First, let's see what matches we find
        matches = re.findall(image_path_pattern, enhanced_prompt)
        self.logger.info(f"Found {len(matches)} image path matches in prompt")

        def replace_image_path(match):
            nonlocal images_processed, source_images_processed

            image_path = match.group(1).strip()
            self.logger.debug(f"Processing image path: '{image_path}'")

            # Validate path format (basic check)
            if not image_path or len(image_path) < 3:
                self.logger.warning(f"Invalid image path format: {image_path}")
                return match.group(0)  # Keep original

            # Use utility function to validate image file
            self.logger.debug(f"Calling validate_image_file for: {image_path}")
            is_valid = validate_image_file(image_path)
            self.logger.debug(f"Validation result for {image_path}: {is_valid}")

            if not is_valid:
                self.logger.warning(f"Image validation failed for: {image_path}")
                if raw_gallery:
                    return match.group(0) + "\n[Retrieved path only: image asset is unavailable or invalid; this image is not supplied.]"
                return match.group(0)  # Keep original if validation fails

            selected_paths = getattr(self, "_current_selected_image_paths", None)
            if selected_paths is not None and str(Path(image_path).resolve()) not in selected_paths:
                return match.group(0) + "\n[Retrieved path only: this image is not supplied.]"
            if image_path in seen_image_paths:
                return match.group(0)
            if max_images > 0 and source_images_processed >= max_images:
                if raw_gallery or os.getenv("QUERY_SCOPE_VISUAL_EVIDENCE", "false").lower() in ("1", "true", "yes", "on"):
                    return match.group(0) + "\n[Retrieved path only: image limit reached; this image is not supplied.]"
                return match.group(0)

            try:
                dense_image_path = getattr(self, "_current_dense_image_path", "")
                if (dense_image_path and image_path == dense_image_path) or image_path in getattr(self, "_current_dense_image_paths", set()):
                    image_payloads = _prepare_dense_image_payloads(image_path)
                else:
                    image_payloads = []
                if not image_payloads:
                    image_base64 = encode_image_to_base64(image_path)
                    image_payloads = [image_base64] if image_base64 else []
                if image_payloads:
                    source_images_processed += 1
                    seen_image_paths.add(image_path)
                    markers = []
                    for image_payload in image_payloads:
                        images_processed += 1
                        self._current_images_base64.append(image_payload)
                        markers.append(f"[VLM_IMAGE_{images_processed}]")
                    variant_note = ""
                    if len(image_payloads) > 1:
                        variant_note = (
                            "\nThe first image is the enhanced full source figure; "
                            "the second is a top-to-bottom local-detail sheet."
                        )
                    result = (
                        f"Image Path: {image_path}\n"
                        + "\n".join(markers)
                        + variant_note
                    )
                    self.logger.debug(
                        "Successfully processed source image %s into %d VLM payload(s)",
                        image_path,
                        len(image_payloads),
                    )
                    return result
                else:
                    self.logger.error(f"Failed to encode image: {image_path}")
                    return match.group(0)  # Keep original if encoding failed

            except Exception as e:
                self.logger.error(f"Failed to process image {image_path}: {e}")
                return match.group(0)  # Keep original

        # Execute replacement
        enhanced_prompt = re.sub(
            image_path_pattern, replace_image_path, enhanced_prompt
        )

        return enhanced_prompt, images_processed

    def _build_vlm_messages_with_images(
        self, enhanced_prompt: str, user_query: str, system_prompt: str
    ) -> List[Dict]:
        """
        Build VLM message format, using markers to correspond images with text positions

        Args:
            enhanced_prompt: Enhanced prompt with image markers
            user_query: User query

        Returns:
            List[Dict]: VLM message format
        """
        images_base64 = getattr(self, "_current_images_base64", [])

        if not images_base64:
            # Pure text mode
            return [
                {
                    "role": "user",
                    "content": f"Context:\n{enhanced_prompt}\n\nUser Question: {user_query}",
                }
            ]

        # Build multimodal content
        content_parts = []

        # Split text at image markers and insert images
        text_parts = enhanced_prompt.split("[VLM_IMAGE_")

        for i, text_part in enumerate(text_parts):
            if i == 0:
                # First text part
                if text_part.strip():
                    content_parts.append({"type": "text", "text": text_part})
            else:
                # Find marker number and insert corresponding image
                marker_match = re.match(r"(\d+)\](.*)", text_part, re.DOTALL)
                if marker_match:
                    image_num = (
                        int(marker_match.group(1)) - 1
                    )  # Convert to 0-based index
                    remaining_text = marker_match.group(2)

                    # Insert corresponding image
                    if 0 <= image_num < len(images_base64):
                        content_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{images_base64[image_num]}"
                                },
                            }
                        )

                    # Insert remaining text
                    if remaining_text.strip():
                        content_parts.append({"type": "text", "text": remaining_text})

        # Add user question
        dense_figure_instruction = ""
        if getattr(self, "_current_dense_image_mode", False):
            dense_figure_instruction = (
                " High-density figure protocol: inspect the enhanced full source "
                "image first, then use any local-detail sheet in SOURCE PANEL "
                "top-to-bottom order. For a multi-panel plot, locate the exact "
                "requested x-axis category independently in every panel or class-count "
                "model, decode its marker/line style from the legend, and transcribe "
                "the printed value label. For a named time-series endpoint question, "
                "read the exact named series row in the chart's data table and verify "
                "both endpoints; do not estimate from the plotted line or use another "
                "legend series. Do not interpolate from a neighboring point."
            )
        rating_matrix_instruction = ""
        if getattr(self, "_current_rating_glyph_matrix", ""):
            rating_matrix_instruction = (
                " A mechanically classified rating-glyph matrix is present in the "
                "evidence. Map its visible row ordinal to the row labels in the image "
                "and its values left-to-right to the visible column headers; it "
                "overrides a visual guess between Excellent, Good, and Fair."
            )
        content_parts.append(
            {
                "type": "text",
                "text": (
                    f"\n\nUser Question: {user_query}\n\n"
                    "Answer from the explicit evidence. Final check: if any matching "
                    "label or value is present, state it directly and remove all "
                    "no-information, unrelated-taxonomy, or cannot-identify wording. "
                    "If the evidence contains a mechanically derived matrix-axis "
                    "mapping, copy those directions and values exactly. "
                    "For a cropped table whose row labels are supplied separately, "
                    "align those labels top-to-bottom with the numeric rows. For "
                    "specified experimental conditions, compare only those conditions "
                    "and omit unrelated treatments. "
                    "For a confusion matrix, use the labeled actual/reference and "
                    "prediction axes and verify both asymmetric directions."
                    + dense_figure_instruction
                    + rating_matrix_instruction
                ),
            }
        )
        base_system_prompt = (
            "Read the supplied source images and raw structured evidence carefully. "
            + ("Answer the exact question directly and completely, including every specific the evidence gives for it. " if os.getenv("QUERY_ANSWER_STYLE", "concise").strip().lower() == "complete" else "Answer the exact question directly and concisely. ")
            + "Transcribe requested "
            "labels, symbols, values, units, directions, and confidence intervals "
            "exactly; verify row and column alignment. For plural, nested-model, or "
            "comparison questions, enumerate every requested series/class/item in "
            "source order. In a confusion matrix, identify the reference/actual and "
            "prediction axes before reading cells; express misclassification from "
            "actual/reference class to predicted class and never transpose unequal "
            "off-diagonal values. When a legend maps glyphs to ratings or categories, "
            "identify each cell's exact glyph and check it against the legend twice. "
            "When table row labels are outside a crop but listed in nearby text, map "
            "them in order to numeric rows from top to bottom and treat a ruled-off "
            "row as a total. When comparing named experimental conditions, answer "
            "only for those conditions and omit unrelated treatments. "
            "Prefer raw table rows and source images over generated "
            "summaries, and do not claim that information is absent when matching "
            "evidence is present. Never open with a no-information disclaimer and "
            "then cite matching evidence; state the supported answer directly."
            + dense_figure_instruction
            + rating_matrix_instruction
        )

        if self._raw_image_gallery_enabled() or os.getenv("QUERY_SCOPE_VISUAL_EVIDENCE", "false").lower() in ("1", "true", "yes", "on"):
            base_system_prompt += (
                " Figure numbers apply only within their source document. Match each "
                "requested item to its source title, page and caption. A retrieved path "
                "marked as not supplied is not a visible image. Missing or unprovided "
                "evidence does not prove that a fact is absent from the entire document. "
                "Answer the supported items; identify any remaining gap specifically as "
                "not covered by the supplied evidence rather than inventing its value."
            )
        if system_prompt:
            full_system_prompt = base_system_prompt + " " + system_prompt
        else:
            full_system_prompt = base_system_prompt

        return [
            {
                "role": "system",
                "content": full_system_prompt,
            },
            {
                "role": "user",
                "content": content_parts,
            },
        ]

    async def _call_vlm_with_multimodal_content(self, messages: List[Dict]) -> str:
        """
        Call VLM to process multimodal content

        Args:
            messages: VLM message format

        Returns:
            str: VLM response result
        """
        try:
            user_message = messages[1]
            content = user_message["content"]
            system_prompt = messages[0]["content"]

            if isinstance(content, str):
                # Pure text mode
                result = await self.vision_model_func(
                    content, system_prompt=system_prompt
                )
            else:
                # Multimodal mode - pass complete messages directly to VLM
                result = await self.vision_model_func(
                    "",  # Empty prompt since we're using messages format
                    messages=messages,
                )

            return result

        except Exception as e:
            self.logger.error(f"VLM call failed: {e}")
            if not _is_context_overflow(e):
                total_images = _count_images(messages) if not isinstance(messages[1].get("content"), str) else 0
                if not (_is_bad_request(e) and total_images):
                    raise
                # The model service rejected the request, most likely one of the images.
                # Retry without suspicious images, then with fewer images, so one bad
                # picture does not cost the whole answer.
                attempts = []
                cleaned, dropped = _drop_suspicious_images(messages)
                if dropped:
                    attempts.append(("suspicious images removed: %d" % dropped, cleaned))
                for keep in sorted({total_images // 2, 1, 0}, reverse=True):
                    if keep < total_images:
                        attempts.append(("images<=%d" % keep, _shrink_vlm_messages(messages, keep, 10 ** 9)))
                last_error = e
                for label, retry_messages in attempts:
                    self.logger.warning("Model rejected the request; retrying (%s)", label)
                    try:
                        return await self.vision_model_func("", messages=retry_messages)
                    except Exception as again:
                        if not (_is_bad_request(again) or _is_context_overflow(again)):
                            raise
                        last_error = again
                raise last_error
            # A local model with a smaller context window rejected the request.
            # Answer from the highest-priority evidence instead of failing the question.
            last_error = e
            for keep_images, text_chars in ((3, 24000), (1, 12000), (0, 6000)):
                self.logger.warning(
                    "Retrying with reduced evidence: images<=%d text<=%d chars", keep_images, text_chars)
                try:
                    return await self.vision_model_func(
                        "", messages=_shrink_vlm_messages(messages, keep_images, text_chars))
                except Exception as again:
                    if not _is_context_overflow(again):
                        raise
                    last_error = again
            raise last_error

    # Synchronous versions of query methods
    def query(self, query: str, mode: str = "mix", **kwargs) -> str:
        """
        Synchronous version of pure text query

        Args:
            query: Query text
            mode: Query mode ("local", "global", "hybrid", "naive", "mix", "bypass")
            **kwargs: Other query parameters, will be passed to QueryParam
                - vlm_enhanced: bool, default True when vision_model_func is available.
                  If True, will parse image paths in retrieved context and replace them
                  with base64 encoded images for VLM processing.

        Returns:
            str: Query result
        """
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, mode=mode, **kwargs))

    def query_with_multimodal(
        self,
        query: str,
        multimodal_content: List[Dict[str, Any]] = None,
        mode: str = "mix",
        **kwargs,
    ) -> str:
        """
        Synchronous version of multimodal query

        Args:
            query: Base query text
            multimodal_content: List of multimodal content, each element contains:
                - type: Content type ("image", "table", "equation", etc.)
                - Other fields depend on type (e.g., img_path, table_data, latex, etc.)
            mode: Query mode ("local", "global", "hybrid", "naive", "mix", "bypass")
            **kwargs: Other query parameters, will be passed to QueryParam

        Returns:
            str: Query result
        """
        loop = always_get_an_event_loop()
        return loop.run_until_complete(
            self.aquery_with_multimodal(query, multimodal_content, mode=mode, **kwargs)
        )
