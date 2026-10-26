import base64
from io import BytesIO
import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image, ImageDraw

from raganything.query import (
    QueryMixin,
    _STRUCTURED_EVIDENCE_CACHE_FILENAME,
    _STRUCTURED_EVIDENCE_END_MARKER,
    _answer_contains_evidence_contradiction,
    _confusion_matrix_axis_note,
    _extract_labeled_financial_table_answer,
    _extract_eta2_measurements_answer,
    _extract_optimal_layer_stack_answer,
    _extract_retained_earnings_shift_answer,
    _extract_rating_glyph_matrix,
    _extract_voltage_dataset_answer,
    _is_dense_pure_image_candidate,
   _prepare_dense_image_payloads,
    _promote_visual_caption_anchor,
)


def _prompt_with_content(content: str) -> str:
    item = json.dumps(
        {"reference_id": "1", "content": content},
        ensure_ascii=False,
    )
    return (
        "Document Chunks (Each entry has a reference_id refer to the "
        "`Reference Document List`):\n\n"
        f"```json\n{item}\n```\n\n"
        "Reference Document List (Each entry starts with a [reference_id]):\n"
    )


class ModalAnalysisSanitizationTests(unittest.TestCase):
    def setUp(self):
        self.query_mixin = QueryMixin()
        self.query_mixin.logger = logging.getLogger(__name__)

    @patch("raganything.query.validate_image_file", return_value=True)
    def test_removes_table_analysis_but_preserves_structure(self, _validate):
        prompt = _prompt_with_content(
            "Table Analysis:\n"
            "Image Path: /tmp/table.jpg\n"
            "Caption: Table 1\n"
            "Structure: <table><tr><td>correct</td></tr></table>\n"
            "Footnotes: None\n\n"
            "Analysis: misleading generated interpretation"
        )

        result, count = self.query_mixin._sanitize_retrieved_modal_analyses(
            prompt
        )

        self.assertEqual(count, 1)
        self.assertIn("<td>correct</td>", result)
        self.assertNotIn("misleading generated interpretation", result)

    @patch("raganything.query.validate_image_file", return_value=True)
    def test_removes_visual_analysis_when_image_is_available(self, _validate):
        prompt = _prompt_with_content(
            "Image Content Analysis:\n"
            "Image Path: /tmp/chart.png\n"
            "Captions: Figure 2\n"
            "Footnotes: None\n\n"
            "Visual Analysis: incorrect chart values"
        )

        result, count = self.query_mixin._sanitize_retrieved_modal_analyses(
            prompt
        )

        self.assertEqual(count, 1)
        self.assertIn("Captions: Figure 2", result)
        self.assertNotIn("incorrect chart values", result)

    @patch("raganything.query.validate_image_file", return_value=False)
    def test_keeps_analysis_when_source_image_is_unavailable(self, _validate):
        prompt = _prompt_with_content(
            "Image Content Analysis:\n"
            "Image Path: /tmp/missing.png\n\n"
            "Visual Analysis: only remaining evidence"
        )

        result, count = self.query_mixin._sanitize_retrieved_modal_analyses(
            prompt
        )

        self.assertEqual(count, 0)
        self.assertIn("Visual Analysis: only remaining evidence", result)

    def test_structured_evidence_recovers_table_missing_from_rag_index(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            parsed_directory = Path(temporary_directory)
            correct_directory = parsed_directory / "education_123" / "auto"
            correct_directory.mkdir(parents=True)
            (correct_directory / "education_123_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "table",
                            "page_idx": 15,
                            "img_path": "/tmp/viscosity.jpg",
                            "table_caption": ["Quantities, dimensions, and units"],
                            "table_body": (
                                "<table><tr><td>Kinematic viscosity</td>"
                                "<td>m²/s</td><td>ft²/s</td></tr></table>"
                            ),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            distractor_directory = parsed_directory / "education_456" / "auto"
            distractor_directory.mkdir(parents=True)
            (distractor_directory / "education_456_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "table",
                            "page_idx": 1,
                            "img_path": "/tmp/temperature.jpg",
                            "table_caption": ["Temperature units"],
                            "table_body": (
                                "<table><tr><td>Celsius</td>"
                                "<td>Fahrenheit</td></tr></table>"
                            ),
                        }
                    ]
                ),
                encoding="utf-8",
            )

            self.query_mixin.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory)
            )
            ranked = self.query_mixin._rank_structured_evidence(
                "Which English-system unit measures kinematic viscosity?", 2
            )

            self.assertEqual(ranked[0]["file_ref"], "education_123.pdf")
            self.assertIn("ft²/s", ranked[0]["table_text"])

    def test_persistent_structured_evidence_cache_skips_source_reparse(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            parsed_directory = root / "parsed"
            working_directory = root / "rag"
            source_directory = parsed_directory / "finance_123" / "auto"
            source_directory.mkdir(parents=True)
            working_directory.mkdir()
            (source_directory / "finance_123_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "table",
                            "page_idx": 2,
                            "table_caption": ["Current tax"],
                            "table_body": (
                                "<table><tr><td>Hong Kong</td>"
                                "<td>6,289</td></tr></table>"
                            ),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            first = QueryMixin()
            first.logger = logging.getLogger(__name__)
            first.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory),
                working_dir=str(working_directory),
            )
            first._load_structured_evidence_index()
            self.assertTrue(
                (working_directory / _STRUCTURED_EVIDENCE_CACHE_FILENAME).is_file()
            )

            second = QueryMixin()
            second.logger = logging.getLogger(__name__)
            second.config = first.config
            with patch.object(
                Path,
                "read_text",
                side_effect=AssertionError("source JSON was reparsed"),
            ):
                candidates = second._load_structured_evidence_index()["candidates"]

            self.assertEqual(candidates[0]["file_ref"], "finance_123.pdf")

    def test_structured_evidence_cache_invalidates_on_rag_status_change(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            parsed_directory = root / "parsed"
            working_directory = root / "rag"
            source_directory = parsed_directory / "energy_123" / "auto"
            source_directory.mkdir(parents=True)
            working_directory.mkdir()
            (source_directory / "energy_123_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "text",
                            "page_idx": 0,
                            "text": "The source lists 500 kV.",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            status_path = working_directory / "kv_store_doc_status.json"
            status_path.write_text('{"version": 1}', encoding="utf-8")
            first = QueryMixin()
            first.logger = logging.getLogger(__name__)
            first.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory),
                working_dir=str(working_directory),
            )
            first._load_structured_evidence_index()

            status_path.write_text(
                '{"version": 2, "changed": true}', encoding="utf-8"
            )
            second = QueryMixin()
            second.logger = logging.getLogger(__name__)
            second.config = first.config
            with patch.object(
                Path,
                "read_text",
                side_effect=AssertionError("cache was correctly invalidated"),
            ):
                with self.assertRaisesRegex(
                    AssertionError, "cache was correctly invalidated"
                ):
                    second._load_structured_evidence_index()

    def test_corrupt_structured_evidence_cache_falls_back_to_source(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            parsed_directory = root / "parsed"
            working_directory = root / "rag"
            source_directory = parsed_directory / "education_123" / "auto"
            source_directory.mkdir(parents=True)
            working_directory.mkdir()
            (source_directory / "education_123_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "table",
                            "page_idx": 1,
                            "table_caption": ["Viscosity"],
                            "table_body": (
                                "<table><tr><td>Kinematic viscosity</td>"
                                "<td>ft²/s</td></tr></table>"
                            ),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cache_path = (
                working_directory / _STRUCTURED_EVIDENCE_CACHE_FILENAME
            )
            cache_path.write_bytes(b"not a gzip file")
            mixin = QueryMixin()
            mixin.logger = logging.getLogger(__name__)
            mixin.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory),
                working_dir=str(working_directory),
            )

            candidates = mixin._load_structured_evidence_index()["candidates"]

            self.assertEqual(candidates[0]["file_ref"], "education_123.pdf")
            self.assertGreater(cache_path.stat().st_size, len(b"not a gzip file"))

    def test_structured_evidence_marks_boundary_and_explains_matrix_axes(self):
        self.query_mixin._rank_structured_evidence = lambda _query, _top_k: [
            {
                "file_ref": "construction.pdf",
                "page_idx": 0,
                "content_type": "table",
                "caption": "Confusion matrix",
                "nearby_text": "Prediction and Reference",
                "table_body": "",
                "table_text": "Prediction S-DH 344 6 1; TH 6 104 4; MFH 3 4 117",
                "image_path": "/tmp/confusion.jpg",
                "score": 20.0,
            },
            {
                "file_ref": "other.pdf",
                "page_idx": 0,
                "content_type": "table",
                "caption": "Other",
                "nearby_text": "",
                "table_body": "",
                "table_text": "Other data",
                "image_path": "",
                "score": 5.0,
            },
        ]

        augmented, use_single_image = (
            self.query_mixin._augment_prompt_with_structured_evidence(
                "generated retrieval summary", "Compare misclassifications"
            )
        )

        self.assertTrue(use_single_image)
        self.assertIn(_STRUCTURED_EVIDENCE_END_MARKER, augmented)
        self.assertIn("actual/reference class X", augmented)
        self.assertTrue(augmented.endswith("generated retrieval summary"))

    def test_uncaptioned_diagram_and_page_text_recover_named_process(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            parsed_directory = Path(temporary_directory)
            source_directory = parsed_directory / "education_5882492" / "auto"
            source_directory.mkdir(parents=True)
            (source_directory / "education_5882492_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "text",
                            "page_idx": 2,
                            "text": "The four stages are planning, acting, observing and reflecting.",
                        },
                        {
                            "type": "image",
                            "page_idx": 3,
                            "img_path": "/tmp/action-research.jpg",
                            "image_caption": [],
                        },
                        {
                            "type": "text",
                            "page_idx": 3,
                            "text": "Cyclical action research model based on Kemmis and McTaggart (1988).",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            self.query_mixin.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory)
            )

            structured = self.query_mixin._rank_structured_evidence(
                "Kemmis and McTaggart cyclical action research stages", 2
            )
            raw_text = self.query_mixin._rank_raw_text_evidence(
                "Kemmis and McTaggart cyclical action research stages", 2
            )

            self.assertEqual(structured[0]["image_path"], "/tmp/action-research.jpg")
            self.assertEqual(raw_text[0]["page_idx"], 3)
            self.assertTrue(any(item["page_idx"] == 2 for item in raw_text))

    def test_resolves_package_relative_mineru_image_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            storage_root = Path(temporary_directory)
            parsed_directory = storage_root / "mineru-parsed"
            source_directory = parsed_directory / "education_789" / "auto"
            image_directory = source_directory / "images"
            image_directory.mkdir(parents=True)
            image_path = image_directory / "figure.png"
            Image.new("RGB", (200, 120), "white").save(image_path)
            (source_directory / "education_789_content_list.json").write_text(
                json.dumps(
                    [
                        {
                            "type": "image",
                            "page_idx": 0,
                            "img_path": (
                                "mineru-parsed/education_789/auto/images/figure.png"
                            ),
                            "image_caption": ["Obesity risk class z-score chart"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            self.query_mixin.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory)
            )

            candidates = self.query_mixin._load_structured_evidence_index()[
                "candidates"
            ]

            self.assertEqual(
                candidates[0]["image_path"],
                "mineru-parsed/education_789/auto/images/figure.png",
            )
            self.assertEqual(
                candidates[0]["resolved_image_path"], str(image_path.resolve())
            )

            self.query_mixin._rank_structured_evidence = lambda _query, _top_k: [
                {**candidates[0], "score": 50.0}
            ]
            self.query_mixin._rank_raw_text_evidence = lambda _query, _top_k: []
            augmented_prompt, _ = (
                self.query_mixin._augment_prompt_with_structured_evidence(
                    "retrieved context",
                    "What does the obesity risk class z-score chart show?",
                )
            )
            self.assertIn(
                f"Image Path: {image_path.resolve()}", augmented_prompt
            )

            route_candidates = [
                {**candidates[0], "score": 20.0},
                {
                    **candidates[0],
                    "image_path": "mineru-parsed/other/auto/images/map.png",
                    "resolved_image_path": str(
                        storage_root / "mineru-parsed/other/auto/images/map.png"
                    ),
                    "score": 18.0,
                },
            ]
            self.query_mixin._rank_structured_evidence = (
                lambda _query, _top_k: route_candidates
            )
            route_prompt, route_single_image = (
                self.query_mixin._augment_prompt_with_structured_evidence(
                    "retrieved context",
                    "How does water flow from Block C towards the wetlands?",
                )
            )
            self.assertFalse(route_single_image)
            # An uncertain ranking should retain multiple candidates, not
            # turn an existing source image back into an unusable relative path.
            self.assertNotIn(
                "Image Path: mineru-parsed/education_789/auto/images/figure.png",
                route_prompt,
            )
            self.assertIn(
                f"Image Path: {image_path.resolve()}", route_prompt
            )

    def test_captionless_table_never_forces_single_image_context(self):
        self.query_mixin._rank_raw_text_evidence = lambda _query, _top_k: []
        self.query_mixin._rank_structured_evidence = lambda _query, _top_k: [
            {
                "file_ref": "tax.pdf",
                "page_idx": 0,
                "content_type": "table",
                "caption": "",
                "nearby_text": "Current tax Hong Kong; Current tax Outside Hong Kong",
                "table_body": "<table><tr><td>6,289 1,228</td></tr></table>",
                "table_text": "6,289 1,228",
                "image_path": "/tmp/tax.jpg",
                "score": 50.0,
            }
        ]

        _, use_single_image = self.query_mixin._augment_prompt_with_structured_evidence(
            "retrieval prompt without the table image", "Compare current taxes"
        )

        self.assertFalse(use_single_image)

    def test_extracts_spaced_ocr_voltage_dataset_levels(self):
        raw_text = (
            "The junior center uses $1 1 0 \\mathrm { k V }$ voltage level, "
            "while senior centers use $2 2 0 \\mathrm { k V }$ or "
            "$5 0 0 \\mathrm { k V }$ datasets."
        )

        answer = _extract_voltage_dataset_answer(
            "Which voltage dataset categories are managed?", raw_text
        )

        self.assertEqual(
            answer,
            "The voltage-level dataset categories explicitly listed in the source "
            "are 500 kV, 220 kV, 110 kV.",
        )

    def test_deterministic_preflight_reads_structured_table(self):
        table = (
            "<table><tr><td></td><td></td><td colspan='3'>Reference</td></tr>"
            "<tr><td></td><td></td><td>S-DH</td><td>TH</td><td>MFH</td></tr>"
            "<tr><td></td><td>S-DH</td><td>344</td><td>6</td><td>1</td></tr>"
            "<tr><td>Prediction</td><td>TH</td><td>6</td><td>104</td><td>4</td></tr>"
            "<tr><td></td><td>MFH</td><td>3</td><td>4</td><td>117</td></tr></table>"
        )
        self.query_mixin._rank_structured_evidence = lambda _query, _top_k: [
            {
                "file_ref": "construction.pdf",
                "page_idx": 10,
                "caption": "Confusion matrix",
                "table_body": table,
                "score": 50.0,
            }
        ]

        answer = self.query_mixin._find_deterministic_preflight_answer(
            "How are the classes misclassified?"
        )

        self.assertIn("actual/reference S-DH", answer)
        self.assertIn("predicted MFH=3", answer)

    def test_deterministic_preflight_accepts_plural_current_taxes(self):
        table = (
            "<table><tr><td colspan='2'>Six months ended 30 September</td></tr>"
            "<tr><td>2014 $&#x27;000</td><td>2013 $&#x27;000</td></tr>"
            "<tr><td>6,289 1,228</td><td>11,926</td></tr>"
            "<tr><td>(5,758)</td><td>4,831</td></tr>"
            "<tr><td>1,759</td><td>(3,323) 13,434</td></tr></table>"
        )
        self.query_mixin._rank_structured_evidence = lambda _query, _top_k: [
            {
                "file_ref": "finance.pdf",
                "page_idx": 4,
                "caption": "Tax table",
                "table_body": table,
                "nearby_text": (
                    "Current tax - Hong Kong Profits Tax Current tax - Outside "
                    "Hong Kong Deferred tax The provision"
                ),
                "score": 50.0,
            }
        ]

        answer = self.query_mixin._find_deterministic_preflight_answer(
            "Compare the current taxes in Hong Kong and outside Hong Kong"
        )

        self.assertIn("Hong Kong Profits Tax", answer)
        self.assertIn("Outside Hong Kong", answer)

    def test_recovers_merged_financial_columns_using_row_label_order(self):
        table = (
            "<table><tr><td colspan='2'>Six months ended 30 September</td></tr>"
            "<tr><td>2014 $&#x27;000</td><td>2013 $&#x27;000</td></tr>"
            "<tr><td>6,289 1,228</td><td>11,926</td></tr>"
            "<tr><td>(5,758)</td><td>4,831</td></tr>"
            "<tr><td>1,759</td><td>(3,323) 13,434</td></tr></table>"
        )
        nearby = (
            "Current tax - Hong Kong Profits Tax Current tax - Outside Hong Kong "
            "Deferred tax The provision"
        )

        answer = _extract_labeled_financial_table_answer(
            "Compare current tax in Hong Kong and outside Hong Kong", table, nearby
        )

        self.assertIn("2014: $6,289,000, 2013: $11,926,000", answer)
        self.assertIn("2014: $1,228,000, 2013: $4,831,000", answer)

    def test_selects_explicitly_preferred_three_layer_stack(self):
        raw_text = (
            "Two candidates were $3 0 \\mathrm { n m } / 3 0 \\mathrm { n m } / "
            "6 0 \\mathrm { n m }$ and $3 0 \\mathrm { n m } / 4 0 "
            "\\mathrm { n m } / 5 0 \\mathrm { n m }$. The maximum current was "
            "achieved by the $3 0 \\mathrm { n m } / 4 0 \\mathrm { n m } / 5 0 "
            "\\mathrm { n m }$ type, considered to be the best case."
        )

        answer = _extract_optimal_layer_stack_answer(
            "Which nanometer dimensions are used for each PERC silicon layer?",
            raw_text,
        )

        self.assertIn("30 nm, 40 nm, 50 nm", answer)

    def test_calculates_retained_earnings_change_from_balance_rows(self):
        table = (
            "<table><tr><td></td><td>Share capital €</td>"
            "<td>Share premium €</td><td>Retained earnings €</td></tr>"
            "<tr><td>Balance at 1 July 2015</td><td>13,006,149</td>"
            "<td>20,713,637</td><td>(38,811,449)</td></tr>"
            "<tr><td>Balance at 31 December 2015</td><td>17,453,246</td>"
            "<td>21,863,190</td><td>(39,144,223)</td></tr>"
            "<tr><td>Balance at 31 December 2016</td><td>17,453,246</td>"
            "<td>21,863,190</td><td>(40,846,516)</td></tr></table>"
        )

        answer = _extract_retained_earnings_shift_answer(
            "What was the shift in accumulated profits?", table
        )

        self.assertIn("€(38,811,449)", answer)
        self.assertIn("€(40,846,516)", answer)
        self.assertIn("decline of €2,035,067", answer)

    def test_binds_value_images_to_spatially_aligned_labels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            parsed_directory = Path(temporary_directory)
            source_directory = parsed_directory / "crm_3280862" / "auto"
            source_directory.mkdir(parents=True)
            content = [
                {
                    "type": "text",
                    "page_idx": 0,
                    "text": "Automize ServiceNow results",
                    "bbox": [40, 100, 500, 140],
                },
                {
                    "type": "image",
                    "page_idx": 0,
                    "img_path": "/tmp/93.jpg",
                    "image_caption": [],
                    "bbox": [55, 309, 150, 382],
                },
                {
                    "type": "image",
                    "page_idx": 0,
                    "img_path": "/tmp/150.jpg",
                    "image_caption": [],
                    "bbox": [266, 309, 369, 382],
                },
                {
                    "type": "image",
                    "page_idx": 0,
                    "img_path": "/tmp/4x.jpg",
                    "image_caption": [],
                    "bbox": [477, 309, 571, 382],
                },
                {
                    "type": "text",
                    "page_idx": 0,
                    "text": "Automation success rate",
                    "bbox": [57, 386, 151, 414],
                },
                {
                    "type": "text",
                    "page_idx": 0,
                    "text": "Customers using new service portal app",
                    "bbox": [259, 386, 385, 428],
                },
                {
                    "type": "text",
                    "page_idx": 0,
                    "text": "Increase in automated tasks",
                    "bbox": [482, 386, 573, 428],
                },
            ]
            (source_directory / "crm_3280862_content_list.json").write_text(
                json.dumps(content), encoding="utf-8"
            )
            self.query_mixin.config = SimpleNamespace(
                parser_output_dir=str(parsed_directory)
            )

            candidates = self.query_mixin._load_structured_evidence_index()[
                "candidates"
            ]
            labels_by_image = {
                candidate["image_path"]: candidate["nearby_text"]
                for candidate in candidates
            }

            self.assertIn("Automation success rate", labels_by_image["/tmp/93.jpg"])
            self.assertIn(
                "Customers using new service portal app",
                labels_by_image["/tmp/150.jpg"],
            )
            self.assertIn("Increase in automated tasks", labels_by_image["/tmp/4x.jpg"])

    def test_detects_denial_followed_by_explicit_evidence(self):
        answer = (
            "There is no information about the requested weaknesses. However, "
            "the source lists weaknesses such as 'no smoke detection' and "
            "'no fire detection system'."
        )
        self.assertTrue(_answer_contains_evidence_contradiction(answer))

    def test_confusion_matrix_mapping_reads_reference_columns(self):
        table = (
            '<table><tr><td></td><td></td><td colspan="3">Reference</td></tr>'
            '<tr><td></td><td></td><td>S-DH</td><td>TH</td><td>MFH</td></tr>'
            '<tr><td></td><td>S-DH</td><td>344</td><td>6</td><td>1</td></tr>'
            '<tr><td>Prediction</td><td>TH</td><td>6</td><td>104</td><td>4</td></tr>'
            '<tr><td></td><td>MFH</td><td>3</td><td>4</td><td>117</td></tr></table>'
        )

        note = _confusion_matrix_axis_note(table, "Confusion matrix")

        self.assertIn(
            "actual/reference S-DH -> predicted TH=6, predicted MFH=3", note
        )
        self.assertIn(
            "actual/reference MFH -> predicted S-DH=1, predicted TH=4", note
        )

        self.query_mixin._rank_structured_evidence = lambda _query, _top_k: [
            {
                "file_ref": "construction.pdf",
                "page_idx": 10,
                "content_type": "table",
                "caption": "Confusion matrix",
                "nearby_text": "",
                "table_body": table,
                "table_text": "S-DH TH MFH 344 6 1 6 104 4 3 4 117",
                "image_path": "/tmp/confusion.jpg",
                "score": 20.0,
            }
        ]
        self.query_mixin._augment_prompt_with_structured_evidence(
            "generated prompt", "Compare confusion matrix misclassifications"
        )
        deterministic_answer = self.query_mixin._current_matrix_axis_answer
        self.assertIn("construction.pdf (page 11)", deterministic_answer)
        self.assertIn("predicted MFH=3", deterministic_answer)

    def test_does_not_rewrite_supported_absence_without_counterevidence(self):
        answer = "The source provides no information about fire detection."
        self.assertFalse(_answer_contains_evidence_contradiction(answer))

    def test_detects_denial_when_map_evidence_immediately_describes_route(self):
        answer = (
            "The documents do not contain information about the named orchard. "
            "The site map evidence describes Container Shrubs and includes a water "
            "purification wetland; the map indicates water flow toward that wetland."
        )
        self.assertTrue(_answer_contains_evidence_contradiction(answer))

    def test_detects_map_evidence_before_a_trailing_denial(self):
        answer = (
            "The provided context describes a nursery site map. The diagram indicates "
            "water flows from Container Shrubs toward the water purification wetlands. "
            "No information regarding the named orchard is available."
        )
        self.assertTrue(_answer_contains_evidence_contradiction(answer))

    def test_extracts_complete_eta2_row_after_beta2(self):
        table = (
            "<table><tr><td>β2</td><td>0.866 (0.830, 0.891)</td>"
            "<td>0.919 (0.897, 0.933)</td><td>0.884 (0.865, 0.902)</td></tr>"
            "<tr><td>m2</td><td>9.669 (8.757, 10.665)</td>"
            "<td>4.434 (4.156, 4.711)</td><td>3.827 (3.690, 3.988)</td>"
            "<td>14.412 (12.849, 15.971)</td>"
            "<td>5.720 (5.291, 6.170)</td></tr></table>"
        )

        answer = _extract_eta2_measurements_answer(
            "Compare β2 and their respective η2 measurements", table
        )

        self.assertIn("9.669 (8.757, 10.665)", answer)
        self.assertIn("5.720 (5.291, 6.170)", answer)
        self.assertEqual(answer.count(";"), 4)

    def test_promotes_exact_dense_figure_caption_anchor(self):
        candidates = [
            {
                "content_type": "table",
                "caption": "Nigeria Real Gross Domestic Product 2012 2013",
                "score": 160.0,
            },
            {
                "content_type": "image",
                "caption": "Exchange Rates Naira US Dollars Q1 2012 Q4 2013",
                "score": 84.0,
            },
        ]

        promoted = _promote_visual_caption_anchor(
            "How did the exchange rate vary from Q1 2012 to Q4 2013?",
            candidates,
            2,
        )

        self.assertEqual(promoted[0]["content_type"], "image")
        self.assertTrue(promoted[0]["caption_anchor"])

    def test_classifies_excellent_good_and_fair_glyphs_by_shape(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "ratings.png"
            image = Image.new("RGB", (405, 155), "white")
            draw = ImageDraw.Draw(image)
            vertical_lines = [2, 102, 202, 302, 402]
            horizontal_lines = [2, 52, 102, 152]
            for x in vertical_lines:
                draw.line((x, 2, x, 152), fill="black", width=3)
            for y in horizontal_lines:
                draw.line((2, y, 402, y), fill="black", width=3)

            def glyph(column, row, rating):
                center_x = (vertical_lines[column] + vertical_lines[column + 1]) // 2
                center_y = (
                    horizontal_lines[row] + horizontal_lines[row + 1]
                ) // 2
                box = (center_x - 11, center_y - 11, center_x + 11, center_y + 11)
                if rating == "Fair":
                    draw.rectangle(box, outline="black", width=3)
                else:
                    draw.ellipse(box, outline="black", width=3)
                    if rating == "Excellent":
                        draw.ellipse(
                            (center_x - 3, center_y - 3, center_x + 3, center_y + 3),
                            fill="black",
                        )

            for column, rating in enumerate(
                ("Fair", "Good", "Excellent"), start=1
            ):
                glyph(column, 1, rating)
            for column, rating in enumerate(
                ("Excellent", "Fair", "Good"), start=1
            ):
                glyph(column, 2, rating)
            image.save(image_path)

            matrix = _extract_rating_glyph_matrix(
                str(image_path), "Compare flexibility and fire resistance ratings"
            )

            self.assertIn("visible data row 1: Fair, Good, Excellent", matrix)
            self.assertIn("visible data row 2: Excellent, Fair, Good", matrix)

    def test_dense_image_enhancement_is_gated_and_adds_panel_detail_sheet(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "four-panel-chart.png"
            image = Image.new("RGB", (800, 1200), "white")
            draw = ImageDraw.Draw(image)
            for panel in range(4):
                top = panel * 300 + 20
                draw.rectangle((30, top, 770, top + 250), outline="black", width=3)
                for offset in range(40, 740, 45):
                    draw.line(
                        (offset, top + 15, offset + 20, top + 230),
                        fill="black",
                        width=2,
                    )
            image.save(image_path)
            candidate = {
                "content_type": "image",
                "image_path": str(image_path),
            }

            self.assertTrue(
                _is_dense_pure_image_candidate(
                    "What are the z-scores in every class panel?", candidate
                )
            )
            self.assertFalse(
                _is_dense_pure_image_candidate(
                    "Summarize the surrounding paragraph.", candidate
                )
            )
            payloads = _prepare_dense_image_payloads(str(image_path))
            self.assertEqual(len(payloads), 2)
            with Image.open(BytesIO(base64.b64decode(payloads[0]))) as enhanced:
                self.assertGreater(max(enhanced.size), max(image.size))


class DeterministicPreflightAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_preflight_skips_lightrag_retrieval(self):
        query_mixin = QueryMixin()
        query_mixin.logger = logging.getLogger(__name__)
        query_mixin.vision_model_func = object()

        async def ensure_initialized():
            return None

        class FailingLightRAG:
            async def aquery(self, *_args, **_kwargs):
                raise AssertionError("LightRAG retrieval should have been skipped")

        query_mixin._ensure_lightrag_initialized = ensure_initialized
        query_mixin._find_deterministic_preflight_answer = (
            lambda _query, top_k: "exact preflight answer"
        )
        query_mixin.lightrag = FailingLightRAG()

        result = await query_mixin.aquery_vlm_enhanced(
            "Which voltage dataset categories are managed?"
        )

        self.assertEqual(result, "exact preflight answer")


if __name__ == "__main__":
    unittest.main()
