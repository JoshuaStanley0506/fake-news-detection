import unittest

import pandas as pd

from src.dataset import COLUMNS, validate_dataset


class DatasetValidationTests(unittest.TestCase):
    def validate(self, values):
        return validate_dataset(pd.DataFrame(values, columns=COLUMNS))

    def test_keeps_headline_only_and_article_only_rows(self):
        clean, report = self.validate([
            (" Score update ", None, " SPORTS ", "1"),
            (None, "An article body", "general", 0.0),
        ])
        self.assertEqual(clean["title"].tolist(), ["Score update", ""])
        self.assertEqual(clean["label"].tolist(), [1, 0])
        self.assertEqual(report["class_counts"]["sports"], {"Fake": 0, "Real": 1})

    def test_reports_invalid_rows_without_coercing_unknown_labels(self):
        clean, report = self.validate([
            ("", " ", "general", 0),
            ("Headline", "", "politics", 1),
            ("Headline", "", "general", "Fake"),
            ("Headline", "", "general", True),
            ("Headline", "", "general", None),
            ("Headline", "", "general", 1),
        ])
        self.assertEqual(clean.index.tolist(), [5])
        self.assertEqual(report["invalid_rows_removed"], 5)
        self.assertEqual(report["blank_content_rows"], 1)
        self.assertEqual(report["invalid_category_rows"], 1)
        self.assertEqual(report["invalid_label_rows"], 2)
        self.assertEqual(report["missing_label_rows"], 1)

    def test_removes_duplicate_bodies_and_all_conflicting_rows(self):
        clean, report = self.validate([
            ("A", "Shared  body", "sports", 1),
            ("B", "Ｓｈａｒｅｄ BODY", "sports", 1),
            ("C", "", "general", 1),
            (" c ", "", "general", 0),
            ("D", "Another body", "general", 1),
            ("E", "Another body", "sports", 1),
        ])
        self.assertEqual(clean.index.tolist(), [0])
        self.assertEqual(report["duplicate_rows_removed"], 1)
        self.assertEqual(report["conflicting_label_groups"], 1)
        self.assertEqual(report["conflicting_category_groups"], 1)
        self.assertEqual(report["conflicting_rows_removed"], 4)

    def test_reports_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "label"):
            validate_dataset(pd.DataFrame(columns=["title", "text", "category"]))


if __name__ == "__main__":
    unittest.main()
