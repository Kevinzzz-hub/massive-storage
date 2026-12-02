"""Deterministic repair of two MinerU text artefacts; no model, network or question data.

1. Letter-spaced lines: ``N u tri ti o n fa cts`` (every glyph cluster separated by a
   space, so no word can be matched or embedded meaningfully).
2. Descender glyphs wrapped as markup: ``Showin<sub>g</sub>``, ``ex<sub>p</sub>lore``.

Words are re-joined with a unigram model whose vocabulary is counted from the clean
text of the same corpus, so the repair never introduces a word the corpus does not use.
Original spaces are the only candidate boundaries: fragments are joined, never split.
Numeric sub/superscripts (``m<sup>2</sup>``) and formula indices are left untouched.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Iterable

_TAG = re.compile(r"<su[bp]>\s*([^<>0-9]{1,4}?)\s*</su[bp]>")
_DESCENDER_TAG = re.compile(r"([A-Za-z]*)<su[bp]>([gpqyj]{1,2})</su[bp]>([A-Za-z]*)")
_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_SHORT_WORDS = frozenset("a i of to in is it on as at by an or be we he if so no do my up us me am go".split())
_TEXT_FIELDS = ("text",)
_LIST_FIELDS = ("image_caption", "img_caption", "image_footnote", "img_footnote", "table_caption",
                "table_footnote", "chart_caption", "chart_footnote")
_LAST_FRAGMENT = re.compile(r"[A-Za-z]+[.,;:!?)]{0,2}")
_MAX_JOIN = 14
_MAX_WORD = 28


def _alpha_tokens(text: str) -> list[str]:
    return [token for token in text.split() if token.isalpha()]


def is_letter_spaced(text: str) -> bool:
    """True when most alphabetic tokens are 1-3 letter glyph clusters."""
    tokens = _alpha_tokens(_TAG.sub(r"\1", text))
    if len(tokens) < 6:
        return False
    mean = sum(map(len, tokens)) / len(tokens)
    short = sum(len(token) <= 2 for token in tokens) / len(tokens)
    # Ordinary prose averages 4-5 letters per token; short questions made of
    # small words ("How do I know ...") must not qualify.
    return mean <= 1.6 or (len(tokens) >= 10 and mean <= 2.3 and short >= 0.6)


def build_vocabulary(texts: Iterable[str]) -> dict[str, float]:
    """Log-probabilities of words counted from clean (unaffected) text only."""
    counts: Counter[str] = Counter()
    for text in texts:
        if not text or "<su" in text or is_letter_spaced(text):
            continue
        counts.update(word.casefold() for word in _WORD.findall(text))
    kept = {word: count for word, count in counts.items()
            if count >= 3 and (len(word) > 2 or word in _SHORT_WORDS)}
    total = sum(kept.values()) or 1
    return {word: math.log(count / total) for word, count in kept.items()}


def _core(token: str) -> str:
    return token.strip("\"“”‘’'.,;:!?()[]{}<>/\\|*").casefold()


def _join_fragments(fragments: list[str], vocabulary: dict[str, float]) -> list[str]:
    size = len(fragments)
    best = [0.0] + [-math.inf] * size
    back = [0] * (size + 1)
    for end in range(1, size + 1):
        for start in range(max(0, end - _MAX_JOIN), end):
            if best[start] == -math.inf:
                continue
            joined = "".join(fragments[start:end])
            if len(joined) > _MAX_WORD:
                continue
            if end - start > 1 and not (all(part.isalpha() for part in fragments[start:end - 1])
                                        and _LAST_FRAGMENT.fullmatch(fragments[end - 1])):
                continue
            core = _core(joined)
            if core in vocabulary:
                score = vocabulary[core] + 0.6 * len(core)
            elif end - start == 1:
                score = -16.0 - 1.5 * len(joined)
            else:
                continue
            if best[start] + score > best[end]:
                best[end], back[end] = best[start] + score, start
    words, end = [], size
    while end > 0:
        start = back[end]
        words.append("".join(fragments[start:end]))
        end = start
    return words[::-1]


def repair_text(text: str, vocabulary: dict[str, float]) -> str:
    """Return ``text`` with both artefacts repaired; unaffected text is returned unchanged."""
    if not isinstance(text, str) or not text:
        return text
    if "\\" in text or "$" in text:
        return text  # LaTeX: spacing is markup, not an OCR artefact
    if is_letter_spaced(text):
        flat = _TAG.sub(r"\1", text)
        lines, joined_any = [], False
        for line in flat.split("\n"):
            fragments = line.split()
            alpha = [part for part in fragments if part.isalpha()]
            if len(alpha) < 4 or sum(map(len, alpha)) / len(alpha) > 2.3:
                lines.append(line)  # this line itself is not letter-spaced
                continue
            words = _join_fragments(fragments, vocabulary)
            joined_any = joined_any or len(words) < len(fragments)
            lines.append(re.sub(r"(?<=[A-Za-z]) - (?=[A-Za-z])", "-", " ".join(words)))
        return "\n".join(lines) if joined_any else text
    if "<su" not in text:
        return text

    def merge(match: re.Match) -> str:
        left, glyph, right = match.groups()
        word = left + glyph + right
        if len(word) >= 3 and word.casefold() in vocabulary:
            return word
        return match.group(0)

    return _DESCENDER_TAG.sub(merge, text)


def corpus_texts(items: Iterable[Any]) -> Iterable[str]:
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in _TEXT_FIELDS:
            if isinstance(item.get(key), str):
                yield item[key]
        for key in _LIST_FIELDS:
            value = item.get(key)
            for part in ([value] if isinstance(value, str) else value or []):
                if isinstance(part, str):
                    yield part


def repair_items(items: list, vocabulary: dict[str, float]) -> int:
    """Repair text, caption and footnote fields in place; return the number of changed fields."""
    changed = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in _TEXT_FIELDS:
            value = item.get(key)
            if isinstance(value, str):
                fixed = repair_text(value, vocabulary)
                if fixed != value:
                    item[key] = fixed
                    changed += 1
        for key in _LIST_FIELDS:
            value = item.get(key)
            if isinstance(value, str):
                fixed = repair_text(value, vocabulary)
                if fixed != value:
                    item[key] = fixed
                    changed += 1
            elif isinstance(value, list):
                for index, part in enumerate(value):
                    if isinstance(part, str):
                        fixed = repair_text(part, vocabulary)
                        if fixed != part:
                            value[index] = fixed
                            changed += 1
    return changed
