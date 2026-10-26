import copy
import tempfile
import unittest
from pathlib import Path

from raganything.evidence_selection import select_scoped_visual_candidates


def visual(file, caption, score=10, path=None, page=0, **extra):
    row = {"file_ref": file, "caption": caption, "score": score,
           "page_idx": page, "content_type": "image",
           "image_path": path or f"/tmp/{file}/{caption}.jpg"}
    return {**row, **extra}


def text(file, raw_text, score=12):
    return {"file_ref": file, "raw_text": raw_text, "score": score}


class ScopedVisualSelectionTests(unittest.TestCase):
    def test_bare_figure_number_does_not_anchor_even_when_top_sources_agree(self):
        a = visual("alpha.pdf", "Figure 1: Rotor diagnostics", 30)
        b = visual("beta.pdf", "Figure 1: Household income", 10)
        result, anchor, confident = select_scoped_visual_candidates(
            "What does Figure 1 show?", [a, b],
            [text("alpha.pdf", "Figure 1 shows rotor diagnostics")], [a, b])
        self.assertFalse(confident)
        self.assertEqual(anchor, "")
        self.assertEqual([c["file_ref"] for c in result], ["alpha.pdf", "beta.pdf"])

    def test_topic_agreement_scopes_figures_without_cross_document_figure_match(self):
        a = visual("alpha.pdf", "Figure 1: Rotor speed calibration", 20)
        unrelated = visual("beta.pdf", "Figure 2: Rotor speed calibration", 19)
        linked = visual("alpha.pdf", "Figure 2: Validation run", path="/tmp/linked.jpg")
        result, anchor, confident = select_scoped_visual_candidates(
            "Compare rotor speed calibration results", [a, unrelated],
            [text("alpha.pdf", "Rotor speed calibration is compared in Figures 1 and 2.")],
            [a, unrelated, linked])
        self.assertTrue(confident)
        self.assertEqual(anchor, "alpha.pdf")
        self.assertEqual([c["image_path"] for c in result], [a["image_path"], linked["image_path"]])
        self.assertEqual(result[1]["selection_reason"], "text_reference")

    def test_explicit_two_pdf_comparison_retains_multiple_sources(self):
        a = visual("alpha.pdf", "Figure 1: Rotor speed calibration", 40)
        b = visual("beta.pdf", "Figure 1: Rotor speed calibration", 10)
        rows, anchor, confident = select_scoped_visual_candidates(
            "Compare rotor speed calibration in alpha.pdf and beta.pdf", [a, b],
            [text("alpha.pdf", "Rotor speed calibration")], [a, b])
        self.assertFalse(confident)
        self.assertEqual(anchor, "")
        self.assertEqual([r["file_ref"] for r in rows], ["alpha.pdf", "beta.pdf"])

    def test_unindexed_second_document_does_not_force_single_source(self):
        a = visual("alpha.pdf", "Rotor speed calibration", 40)
        rows, _, confident = select_scoped_visual_candidates(
            "Compare alpha.pdf and missing.pdf rotor speed calibration", [a],
            [text("alpha.pdf", "Rotor speed calibration")], [a])
        self.assertFalse(confident)
        self.assertEqual(len(rows), 1)

    def test_natural_multi_document_request_keeps_original_ranking(self):
        a = visual("alpha.pdf", "Rotor speed calibration", 40)
        b = visual("beta.pdf", "Rotor speed calibration", 10)
        rows, _, confident = select_scoped_visual_candidates(
            "Compare rotor speed calibration across documents", [a, b],
            [text("alpha.pdf", "Rotor speed calibration")], [a, b])
        self.assertFalse(confident)
        self.assertEqual([r["file_ref"] for r in rows], ["alpha.pdf", "beta.pdf"])

    def test_ambiguous_source_keeps_original_order(self):
        a = visual("alpha.pdf", "Rotor speed calibration", 20)
        b = visual("beta.pdf", "Rotor speed calibration", 19)
        rows, anchor, confident = select_scoped_visual_candidates(
            "Which rotor calibration results differ?", [a, b],
            [text("beta.pdf", "Rotor calibration results")], [a, b])
        self.assertFalse(confident)
        self.assertEqual(anchor, "")
        self.assertEqual([r["image_path"] for r in rows], [a["image_path"], b["image_path"]])

    def test_complete_distinctive_caption_can_anchor_without_raw_text(self):
        a = visual("alpha.pdf", "Figure 3: Rotor speed calibration", 20)
        b = visual("beta.pdf", "Figure 3: Hydraulic pressure", 19)
        rows, anchor, confident = select_scoped_visual_candidates(
            "Explain rotor speed calibration", [a, b], [], [a, b])
        self.assertTrue(confident)
        self.assertEqual(anchor, "alpha.pdf")
        self.assertEqual([r["file_ref"] for r in rows], ["alpha.pdf"])

    def test_explicit_filename_keeps_topic_anchor_and_adds_only_referenced_figures(self):
        a = visual("alpha.pdf", "Figure 1: Operating procedure", 10)
        unrelated_ranked = visual("alpha.pdf", "Figure 9: Staffing", 9)
        linked = visual("alpha.pdf", "Figure 2: Emergency shutdown", path="/tmp/linked.jpg")
        linked.pop("score")
        unseen_unrelated = visual("alpha.pdf", "Figure 4: Building exterior", path="/tmp/exterior.jpg")
        rows, _, confident = select_scoped_visual_candidates(
            "Compare Figures 1 and 2 in ALPHA.PDF", [a, unrelated_ranked], [],
            [a, linked, unseen_unrelated], top_k=2)
        self.assertTrue(confident)
        self.assertEqual([r["image_path"] for r in rows], [a["image_path"], linked["image_path"]])
        self.assertEqual(rows[1]["score"], 0.0)
        self.assertEqual(rows[1]["selection_reason"], "query_reference")

    def test_reference_kind_and_number_are_exact(self):
        a = visual("alpha.pdf", "Figure 1: Rotor speed", 10)
        figure2 = visual("alpha.pdf", "Figure 2: Detail", path="/tmp/f2.jpg")
        table2 = visual("alpha.pdf", "Table 2: Summary", path="/tmp/t2.jpg", content_type="table")
        figure20 = visual("alpha.pdf", "Figure 20: Appendix", path="/tmp/f20.jpg")
        rows, _, _ = select_scoped_visual_candidates(
            "alpha.pdf Figure 1 and Table 2", [a], [], [a, figure2, table2, figure20])
        self.assertEqual([r["image_path"] for r in rows], [a["image_path"], table2["image_path"]])

    def test_top_topic_figure_is_retained_before_references_when_capacity_is_one(self):
        a = visual("alpha.pdf", "Figure 1: Overview", 10)
        b = visual("alpha.pdf", "Figure 2: Detail", path="/tmp/f2.jpg")
        rows, _, _ = select_scoped_visual_candidates(
            "alpha.pdf Figure 2", [a], [], [a, b], top_k=1)
        self.assertEqual(rows[0]["image_path"], a["image_path"])

    def test_same_image_aliases_do_not_use_two_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "chart.jpg")
            a = visual("alpha.pdf", "Figure 1: Overview", image_path="relative/chart.jpg", resolved_image_path=path)
            alias = visual("alpha.pdf", "Figure 1: Overview", image_path=path)
            b = visual("alpha.pdf", "Figure 2: Detail", path="/tmp/f2.jpg")
            rows, _, _ = select_scoped_visual_candidates(
                "alpha.pdf Figures 1 and 2", [a, alias, b], [], [a, alias, b])
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["image_path"], b["image_path"])

    def test_inputs_are_not_mutated_and_metadata_is_retained(self):
        a = visual("alpha.pdf", "Figure 1: Overview", page=4, nearby_text="Scope")
        b = visual("alpha.pdf", "Figure 2: Detail", path="/tmp/f2.jpg", page=5)
        inputs = ([a], [text("alpha.pdf", "See Figure 2")], [a, b])
        before = copy.deepcopy(inputs)
        rows, _, _ = select_scoped_visual_candidates("alpha.pdf Figure 1", *inputs)
        self.assertEqual(inputs, before)
        self.assertEqual(rows[0]["page_idx"], 4)
        self.assertEqual(rows[0]["nearby_text"], "Scope")
        self.assertEqual(rows[1]["page_idx"], 5)

    def test_named_unknown_document_does_not_anchor_by_similar_caption(self):
        a = visual("alpha.pdf", "Rotor speed calibration", 40)
        rows, anchor, confident = select_scoped_visual_candidates(
            "Explain rotor speed calibration in missing.pdf", [a],
            [text("alpha.pdf", "Rotor speed calibration")], [a])
        self.assertFalse(confident)
        self.assertEqual(anchor, "")
        self.assertEqual(len(rows), 1)

    def test_reference_ranges_expand_only_within_the_same_kind(self):
        a = visual("alpha.pdf", "Figure 1: Overview", 10)
        b = visual("alpha.pdf", "Figure 2: Detail", path="/tmp/f2.jpg")
        c = visual("alpha.pdf", "Figure 3: Detail", path="/tmp/f3.jpg")
        d = visual("alpha.pdf", "Table 3: Detail", path="/tmp/t3.jpg")
        rows, _, _ = select_scoped_visual_candidates(
            "alpha.pdf Figures 1-3", [a], [], [a, b, c, d])
        self.assertEqual([r["image_path"] for r in rows], [a["image_path"], b["image_path"], c["image_path"]])

    def test_empty_input_and_zero_capacity_are_safe(self):
        self.assertEqual(select_scoped_visual_candidates("Figure 1", [], [], []), ([], "", False))
        a = visual("alpha.pdf", "Overview")
        self.assertEqual(select_scoped_visual_candidates("alpha.pdf", [a], [], [a], top_k=0), ([], "", False))


if __name__ == "__main__":
    unittest.main()