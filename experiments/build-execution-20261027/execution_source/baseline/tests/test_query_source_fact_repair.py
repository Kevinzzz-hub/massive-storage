import unittest
from raganything.query import _answer_repair_preserves_source_facts

class TestSourceFactRepairGuard(unittest.TestCase):
    def test_keeps_dates_and_named_source_with_unquoted_label(self):
        draft='The "Supply dashboard" lists Notice 30-08-2018 and Expiration 04-10-2018.'
        rewritten='Supply dashboard: Notice 30-08-2018; Expiration 04-10-2018.'
        self.assertTrue(_answer_repair_preserves_source_facts(draft,rewritten))

    def test_rejects_switch_to_another_panel_and_dates(self):
        draft='The "Supply dashboard" lists 30-08-2018 / 04-10-2018. Another panel lists 01-06-2016 / 01-05-2018.'
        rewritten='Another panel lists 01-06-2016 / 01-05-2018.'
        self.assertFalse(_answer_repair_preserves_source_facts(draft,rewritten))

    def test_rejects_day_month_swap_even_when_all_digits_exist(self):
        self.assertFalse(_answer_repair_preserves_source_facts('Expires 04-10-2018.','Expires 10-04-2018.'))

    def test_rejects_label_loss_even_when_values_remain(self):
        self.assertFalse(_answer_repair_preserves_source_facts('"Operating costs": 12.5 million.','Revenue: 12.5 million.'))

    def test_normalizes_thousands_spaces_and_date_separators(self):
        self.assertTrue(_answer_repair_preserves_source_facts('“Annual view”: 4,888; 25 %; 04/10/2018.','Annual view: 4888; 25%; 04-10-2018.'))

    def test_rejects_loss_of_a_condition_value(self):
        self.assertFalse(_answer_repair_preserves_source_facts('High 62%; low 38%.','High 62%.'))

    def test_accepts_unicode_date_hyphens_without_losing_date_identity(self):
        self.assertTrue(_answer_repair_preserves_source_facts('Expires 04‑10‑2018.','Expires 04-10-2018.'))

    def test_rejects_day_month_swap_with_unicode_hyphens(self):
        self.assertFalse(_answer_repair_preserves_source_facts('Expires 04‑10‑2018.','Expires 10‑04‑2018.'))

    def test_rejects_empty_rewrite(self):
        self.assertFalse(_answer_repair_preserves_source_facts('An observed effect.',''))

if __name__=='__main__':unittest.main()