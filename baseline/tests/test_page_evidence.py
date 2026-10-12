import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from raganything.page_evidence import render_source_page_evidence, should_include_cover


class FakePixmap:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def save(self, filename):
        Image.new('RGB', (self.width, self.height), '#d8e5ef').save(filename)


class FakePage:
    def __init__(self, renderer, number):
        self.renderer = renderer
        self.number = number
        self.rect = SimpleNamespace(width=renderer.width, height=renderer.height)

    def get_text(self, _kind):
        return f'Original source text on page {self.number + 1}'

    def get_pixmap(self, *, matrix, alpha):
        self.renderer.rendered.append(self.number)
        return FakePixmap(math.ceil(self.rect.width * matrix[0]), math.ceil(self.rect.height * matrix[1]))


class FakeDocument:
    def __init__(self, renderer):
        self.renderer = renderer
        self.needs_pass = renderer.encrypted

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __len__(self):
        return self.renderer.pages

    def load_page(self, index):
        return FakePage(self.renderer, index)


class FakeRenderer:
    def __init__(self, pages=8, width=600, height=800, encrypted=False, broken=False):
        self.pages = pages
        self.width = width
        self.height = height
        self.encrypted = encrypted
        self.broken = broken
        self.rendered = []
        self.opened = []

    def open(self, filename):
        self.opened.append(filename)
        if self.broken:
            raise RuntimeError('Invalid PDF')
        return FakeDocument(self)

    @staticmethod
    def Matrix(horizontal, vertical):
        return horizontal, vertical


class PageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.parsed = self.root / 'parsed'
        self.cache = self.root / 'cache'
        self.pdf = self.make_pdf('source.pdf')
        self.renderer = FakeRenderer()
        self.patch = patch('raganything.page_evidence._load_renderer', return_value=self.renderer)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.directory.cleanup()

    def make_pdf(self, filename):
        stem = Path(filename).stem
        path = self.parsed / stem / 'auto' / f'{stem}_origin.pdf'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'%PDF-1.7 source placeholder')
        return path

    def render(self, sources=None, **options):
        if sources is None:
            sources = [{'file_ref': 'source.pdf', 'page_idx': 2, 'score': 17, 'raw_text': 'Parsed text'}]
        return render_source_page_evidence(sources, parser_output_dir=self.parsed, cache_dir=self.cache, **options)

    def test_selected_page_keeps_provenance_and_original_pdf(self):
        original_bytes = self.pdf.read_bytes()
        result = self.render()
        self.assertEqual(len(result), 1)
        item = result[0]
        self.assertEqual((item['file_ref'], item['page_idx'], item['score']), ('source.pdf', 2, 17))
        self.assertEqual(item['source_kind'], 'original_pdf_page')
        self.assertEqual(item['nearby_text'], 'Original source text on page 3')
        self.assertEqual(Path(item['original_pdf_path']), self.pdf)
        self.assertTrue(Path(item['image_path']).is_relative_to(self.cache))
        self.assertEqual(self.pdf.read_bytes(), original_bytes)

    def test_generic_visual_query_adds_only_anchor_cover(self):
        self.make_pdf('other.pdf')
        result = self.render([
            {'file_ref': 'source.pdf', 'page_idx': 2},
            {'file_ref': 'other.pdf', 'page_idx': 3},
        ], query='Which symbols appear in the illustration?', max_pages=4)
        self.assertEqual([(item['file_ref'], item['page_idx']) for item in result],
                         [('source.pdf', 2), ('source.pdf', 0), ('other.pdf', 3)])

    def test_numbered_figure_does_not_add_cover(self):
        result = self.render(query='Which symbols appear in Figure 4?')
        self.assertEqual([item['page_idx'] for item in result], [2])

    def test_explicit_cover_is_prioritized_under_one_page_limit(self):
        result = self.render(query='What picture appears on the cover?', max_pages=1)
        self.assertEqual([item['page_idx'] for item in result], [0])

    def test_existing_pages_and_duplicate_sources_are_skipped(self):
        sources = [{'file_ref': 'source.pdf', 'page_idx': index} for index in [2, 2, 0, 1]]
        result = self.render(sources, include_cover=True, existing_pages=[('source.pdf', 2), ('source.pdf', 0)])
        self.assertEqual([item['page_idx'] for item in result], [1])
        self.assertEqual(self.renderer.rendered, [1])

    def test_size_and_page_limits_are_applied_before_large_raster(self):
        self.renderer.width = 100_000
        self.renderer.height = 80_000
        result = self.render([{'file_ref': 'source.pdf', 'page_idx': number} for number in range(6)],
                             max_pages=99, max_edge=400, max_pixels=80_000)
        self.assertEqual(len(result), 4)
        with Image.open(result[0]['image_path']) as image:
            self.assertLessEqual(max(image.size), 400)
            self.assertLessEqual(image.width * image.height, 80_000)

    def test_cache_reuses_render_and_invalidates_when_pdf_changes(self):
        first = self.render()[0]['image_path']
        self.assertEqual(self.render()[0]['image_path'], first)
        self.assertEqual(self.renderer.rendered, [2])
        self.pdf.write_bytes(self.pdf.read_bytes() + b' new revision')
        second = self.render()[0]['image_path']
        self.assertNotEqual(first, second)
        self.assertEqual(self.renderer.rendered, [2, 2])

    def test_corrupt_cached_image_is_replaced_without_reusing_invalid_bytes(self):
        first = self.render()[0]['image_path']
        Path(first).write_bytes(b'broken image')
        self.assertEqual(self.render()[0]['image_path'], first)
        self.assertEqual(self.renderer.rendered, [2, 2])
        with Image.open(first) as image:
            image.verify()

    def test_unsafe_or_non_pdf_references_never_open_pdf(self):
        names = ['../source.pdf', '..\\source.pdf', '/source.pdf', 'C:\\source.pdf',
                 'https://example.org/source.pdf', 'source.txt', '', None]
        result = self.render([{'file_ref': name, 'page_idx': 0} for name in names])
        self.assertEqual(result, [])
        self.assertEqual(self.renderer.opened, [])

    def test_symlink_to_unselected_external_pdf_is_rejected(self):
        outside = self.root / 'outside.pdf'
        outside.write_bytes(b'PDF outside parser root')
        self.pdf.unlink()
        self.pdf.symlink_to(outside)
        self.assertEqual(self.render(), [])
        self.assertEqual(self.renderer.opened, [])

    def test_cache_symlink_does_not_overwrite_external_image(self):
        image_path = Path(self.render()[0]['image_path'])
        external = self.root / 'external.png'
        Image.new('RGB', (8, 8), 'red').save(external)
        original_bytes = external.read_bytes()
        image_path.unlink()
        image_path.symlink_to(external)
        self.assertEqual(self.render(), [])
        self.assertEqual(external.read_bytes(), original_bytes)

    def test_invalid_pages_missing_pdf_and_encrypted_pdf_fall_back(self):
        invalid = [-1, True, '2', 2.5, None, 8]
        self.assertEqual(self.render([{'file_ref': 'source.pdf', 'page_idx': page} for page in invalid]), [])
        self.assertEqual(self.render([{'file_ref': 'missing.pdf', 'page_idx': 0}]), [])
        self.renderer.encrypted = True
        self.assertEqual(self.render(), [])

    def test_missing_optional_renderer_returns_empty_without_cache_write(self):
        with patch('raganything.page_evidence._load_renderer', return_value=None):
            self.assertEqual(self.render(), [])
        self.assertFalse(self.cache.exists())

    def test_corrupt_pdf_failure_does_not_escape_or_leave_temp_images(self):
        self.renderer.broken = True
        with self.assertLogs('raganything.page_evidence', level='DEBUG') as logs:
            self.assertEqual(self.render(), [])
        self.assertIn('Invalid PDF', '\n'.join(logs.output))
        self.assertEqual(list(self.cache.glob('*.png')), [])

    def test_pdf_page_count_bound_does_not_render(self):
        self.renderer.pages = 2001
        self.assertEqual(self.render(), [])
        self.assertEqual(self.renderer.rendered, [])

    def test_pdf_file_size_bound_is_checked_before_opening_renderer(self):
        with self.pdf.open('r+b') as source:
            source.truncate(100 * 1024 * 1024 + 1)
        self.assertEqual(self.render(), [])
        self.assertEqual(self.renderer.opened, [])

    def test_tiny_or_zero_pixel_limits_never_expand_requested_bounds(self):
        self.assertEqual(self.render(max_edge=0), [])
        self.assertEqual(self.render(max_pixels=0), [])
        result = self.render(max_edge=32, max_pixels=900)
        self.assertEqual(len(result), 1)
        with Image.open(result[0]['image_path']) as image:
            self.assertLessEqual(max(image.size), 32)
            self.assertLessEqual(image.width * image.height, 900)

    def test_explicit_pdf_root_resolves_only_same_selected_filename(self):
        originals = self.root / 'originals'
        originals.mkdir()
        (originals / 'source.pdf').write_bytes(b'%PDF-1.7 alternate original')
        self.pdf.unlink()
        result = self.render(pdf_roots=[originals])
        self.assertEqual(Path(result[0]['original_pdf_path']), originals / 'source.pdf')
        self.assertEqual(self.render(), [])

    def test_source_dicts_and_cropped_image_paths_are_never_mutated(self):
        crop = self.root / 'crop.png'
        Image.new('RGB', (6, 7), 'blue').save(crop)
        sources = [{'file_ref': 'source.pdf', 'page_idx': 2, 'image_path': str(crop), 'caption': 'Original crop'}]
        original_sources = [dict(item) for item in sources]
        original_crop = crop.read_bytes()
        result = self.render(sources)
        self.assertEqual(sources, original_sources)
        self.assertEqual(crop.read_bytes(), original_crop)
        self.assertNotEqual(result[0]['image_path'], str(crop))

    def test_zero_limit_and_invalid_geometry_do_not_render(self):
        self.assertEqual(self.render(max_pages=0), [])
        self.renderer.width = float('inf')
        self.assertEqual(self.render(), [])
        self.assertEqual(self.renderer.rendered, [])

    def test_cover_query_heuristic_has_no_answer_or_document_specific_rules(self):
        self.assertTrue(should_include_cover('What currencies are depicted by symbols?'))
        self.assertTrue(should_include_cover('What appears on the cover shown near Figure 3?'))
        self.assertFalse(should_include_cover('What is the value shown in Figure 3?'))
        self.assertFalse(should_include_cover('Which symbols appear in Fig. 3?'))
        self.assertFalse(should_include_cover('What are the results?'))


class ActualPdfRenderingTests(unittest.TestCase):
    def test_actual_pdf_page_and_cover_render_to_bounded_cached_images(self):
        try:
            import fitz
        except ImportError:
            self.skipTest('Optional PyMuPDF renderer is not installed')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parsed = root / 'parsed'
            pdf = parsed / 'report' / 'auto' / 'report_origin.pdf'
            pdf.parent.mkdir(parents=True)
            with fitz.open() as document:
                for index in range(3):
                    page = document.new_page(width=600, height=800)
                    page.insert_text((40, 40), f'Actual original page {index + 1}')
                    page.draw_rect(fitz.Rect(30, 60, 350, 700), color=(1, 0, 0))
                document.save(str(pdf))
            original_bytes = pdf.read_bytes()
            result = render_source_page_evidence(
                [{'file_ref': 'report.pdf', 'page_idx': 2}], parser_output_dir=parsed,
                cache_dir=root / 'cache', query='Which symbols appear?', max_edge=500,
                max_pixels=180_000,
            )
            self.assertEqual([item['page_idx'] for item in result], [2, 0])
            self.assertIn('Actual original page 3', result[0]['nearby_text'])
            self.assertIn('Actual original page 1', result[1]['nearby_text'])
            for item in result:
                with Image.open(item['image_path']) as image:
                    self.assertLessEqual(max(image.size), 500)
                    self.assertLessEqual(image.width * image.height, 180_000)
                    image.verify()
            self.assertEqual(pdf.read_bytes(), original_bytes)
            repeated = render_source_page_evidence(
                [{'file_ref': 'report.pdf', 'page_idx': 2}], parser_output_dir=parsed,
                cache_dir=root / 'cache', query='Which symbols appear?', max_edge=500,
                max_pixels=180_000,
            )
            self.assertEqual([item['image_path'] for item in result], [item['image_path'] for item in repeated])


if __name__ == '__main__':
    unittest.main()