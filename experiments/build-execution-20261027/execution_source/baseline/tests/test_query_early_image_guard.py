import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from raganything.query import QueryMixin, _STRUCTURED_EVIDENCE_END_MARKER
from raganything.utils import encode_image_to_base64


class EarlyImageGuardTests(unittest.IsolatedAsyncioTestCase):
    async def _query(self, image_path):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        mixin.config = SimpleNamespace()
        calls = []

        async def ready():
            return None

        class Retrieval:
            async def aquery(self, *_args, **_kwargs):
                calls.append('retrieval')
                return 'Retrieved text evidence'

        async def vision(*_args, **_kwargs):
            return 'text answer'

        async def image_answer(_messages):
            return 'image answer'

        def augment(prompt, _query, **_kwargs):
            if prompt:
                return prompt, False
            mixin._current_single_image_path = str(image_path)
            return (
                f'Source: example.pdf, page 1\nImage Path: {image_path}\n'
                f'{_STRUCTURED_EVIDENCE_END_MARKER}\nold context',
                True,
            )

        mixin._ensure_lightrag_initialized = ready
        mixin._find_deterministic_preflight_answer = lambda *_a, **_k: ''
        mixin._augment_prompt_with_structured_evidence = augment
        mixin.lightrag = Retrieval()
        mixin.vision_model_func = vision
        mixin._call_vlm_with_multimodal_content = image_answer
        with patch('raganything.query.encode_image_to_base64', wraps=encode_image_to_base64) as encode:
            result = await mixin.aquery_vlm_enhanced('What does the image show?', early_structured_single_image=True)
        return result, calls, encode.call_count

    async def test_valid_image_skips_retrieval_and_encodes_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'valid.png'
            Image.new('RGB', (8, 8), 'white').save(path)
            result, calls, encodes = await self._query(path)
        self.assertEqual(result, 'image answer')
        self.assertEqual(calls, [])
        self.assertEqual(encodes, 1)

    async def test_missing_image_falls_back_to_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            result, calls, encodes = await self._query(Path(directory) / 'missing.png')
        self.assertEqual(result, 'text answer')
        self.assertEqual(calls, ['retrieval'])
        self.assertEqual(encodes, 0)

    async def test_corrupt_image_falls_back_to_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'corrupt.png'
            path.write_bytes(b'not a real png')
            result, calls, encodes = await self._query(path)
        self.assertEqual(result, 'text answer')
        self.assertEqual(calls, ['retrieval'])
        self.assertEqual(encodes, 0)


if __name__ == '__main__':
    unittest.main()
