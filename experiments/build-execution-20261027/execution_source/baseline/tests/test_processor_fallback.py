import unittest

from raganything.processor import ProcessorMixin


class ProcessorFallbackTests(unittest.TestCase):
    def test_raw_table_fallback_preserves_values_and_units(self):
        processor = ProcessorMixin()
        description, entity_info = processor._build_modal_fallback(
            {
                "type": "table",
                "page_idx": 15,
                "table_caption": ["Quantities, dimensions, and units"],
                "table_body": (
                    "<table><tr><td>Kinematic viscosity</td>"
                    "<td>m²/s</td><td>ft²/s</td></tr></table>"
                ),
            },
            "table",
            3,
        )

        self.assertIn("Kinematic viscosity", description)
        self.assertIn("ft²/s", description)
        self.assertEqual(entity_info["entity_type"], "table")


if __name__ == "__main__":
    unittest.main()
