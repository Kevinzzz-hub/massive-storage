"""Minimal PyMuPDF (fitz) stand-in backed by pypdfium2.

``raganything.page_evidence`` renders original source pages with PyMuPDF when
it is installed. The official competition environment installs pypdfium2 (a
direct dependency of mineru) but not PyMuPDF, so this module offers the small
subset of the fitz API that page_evidence uses: ``open``, ``Rect``, ``Matrix``,
``Document.needs_pass/len/load_page``, ``Page.rect/get_pixmap/get_text`` and
``Pixmap.width/height/save``. Coordinates follow fitz: points, origin top-left.
"""
from __future__ import annotations

import threading

import pypdfium2 as pdfium

_LOCK = threading.RLock()  # pdfium is not thread-safe


class Rect:
    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = float(x0), float(y0), float(x1), float(y1)

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


class Matrix:
    def __init__(self, sx, sy):
        self.a, self.d = float(sx), float(sy)


class Pixmap:
    def __init__(self, image):
        self._image = image
        self.width, self.height = image.size

    def save(self, path):
        self._image.save(path, format="PNG")


class Page:
    def __init__(self, page):
        self._page = page
        w, h = page.get_size()
        self._w, self._h = float(w), float(h)
        self.rect = Rect(0, 0, w, h)

    def get_pixmap(self, matrix=None, alpha=False, clip=None):
        scale = matrix.a if matrix is not None else 1.0
        crop = (0, 0, 0, 0)
        if clip is not None:
            left = max(0.0, clip.x0)
            top = max(0.0, clip.y0)
            right = max(0.0, self._w - clip.x1)
            bottom = max(0.0, self._h - clip.y1)
            crop = (left, bottom, right, top)
        with _LOCK:
            bitmap = self._page.render(scale=scale, crop=crop)
            image = bitmap.to_pil().convert("RGB")
        return Pixmap(image)

    def get_text(self, kind="text", clip=None):
        with _LOCK:
            textpage = self._page.get_textpage()
            try:
                if clip is None:
                    text = textpage.get_text_range()
                else:
                    text = textpage.get_text_bounded(
                        left=clip.x0, bottom=self._h - clip.y1,
                        right=clip.x1, top=self._h - clip.y0)
            finally:
                textpage.close()
        return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


class Document:
    needs_pass = False

    def __init__(self, path):
        with _LOCK:
            self._doc = pdfium.PdfDocument(path)

    def __len__(self):
        return len(self._doc)

    def load_page(self, index):
        with _LOCK:
            return Page(self._doc[index])

    def close(self):
        with _LOCK:
            self._doc.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def open(path):  # noqa: A001 - mirrors fitz.open
    return Document(path)
