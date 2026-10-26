import logging
import os
import unittest
from unittest.mock import patch

from raganything.query import (
    QueryMixin,
    _STRUCTURED_EVIDENCE_END_MARKER,
    _select_relevant_raw_text_excerpt,
)


class RelevantRawTextExcerptTests(unittest.TestCase):
    def test_relevant_tail_keeps_complete_sequence_and_source_order(self):
        text = (
            'The inspection purpose is described at the start. '
            + 'Unrelated material properties are listed here. ' * 25
            + 'The stages of corrosion testing are preparation, exposure, '
              'assessment, and reporting. '
            + 'The exposure stage uses a salt chamber for 24 hours.'
        )
        excerpt = _select_relevant_raw_text_excerpt(
            text, 'What are the stages of corrosion testing and how long is exposure?', 310
        )
        self.assertLessEqual(len(excerpt), 310)
        self.assertIn('preparation, exposure, assessment, and reporting', excerpt)
        self.assertIn('24 hours', excerpt)
        self.assertLess(excerpt.index('preparation'), excerpt.index('24 hours'))

    def test_no_query_overlap_uses_conservative_prefix(self):
        text = 'Opening source sentence. ' + 'Unrelated details. ' * 20
        excerpt = _select_relevant_raw_text_excerpt(text, 'astronomy galaxies', 45)
        self.assertEqual(excerpt, text[:45])
        self.assertLessEqual(len(excerpt), 45)

    def test_page_allocation_reaches_later_candidate_without_extra_budget(self):
        mixin = QueryMixin()
        mixin.logger = logging.getLogger(__name__)
        query = 'Which stages occur in a coating inspection process?'
        candidates = [
            {
                'file_ref': 'manual.pdf', 'page_idx': page,
                'raw_text': 'General background about material handling. ' * 65
                    + ('The coating inspection stages are setup, visual check, '
                       'measurement, and sign-off.' if page == 3 else ''),
                'score': 40.0 - page,
            }
            for page in range(4)
        ]
        mixin._rank_structured_evidence = lambda *_args: []
        mixin._rank_raw_text_evidence = lambda *_args: candidates
        with patch.dict(os.environ, {'QUERY_RELEVANT_TEXT_WINDOWS': 'true'}):
            prompt, single_image = mixin._augment_prompt_with_structured_evidence('', query)
        self.assertFalse(single_image)
        self.assertIn('page 4', prompt)
        self.assertIn('setup, visual check, measurement, and sign-off', prompt)
        section = prompt.split(_STRUCTURED_EVIDENCE_END_MARKER, 1)[0]
        raw_blocks = section.split('Raw text source: ')[1:]
        self.assertEqual(len(raw_blocks), 4)
        # Count source headers and excerpts; trailing OCR instruction is outside the blocks.
        self.assertLessEqual(sum(len(block.split('\n\n', 1)[0]) + len('Raw text source: ') for block in raw_blocks), 3200)
        with patch.dict(os.environ, {'QUERY_RELEVANT_TEXT_WINDOWS': 'false'}):
            old_prompt, _ = mixin._augment_prompt_with_structured_evidence('', query)
        self.assertNotIn('page 4', old_prompt)


if __name__ == '__main__':
    unittest.main()
