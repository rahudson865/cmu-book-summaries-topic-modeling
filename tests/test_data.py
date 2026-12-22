import unittest
import pandas as pd
from train import prepare_frame


class DataValidationTests(unittest.TestCase):
    def test_missing_and_blank_removed(self):
        frame = pd.DataFrame({"title": ["A", "B", "C", "D"], "summary": ["text", None, "", "  "]})
        self.assertEqual(prepare_frame(frame)["title"].tolist(), ["A"])

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "summary"):
            prepare_frame(pd.DataFrame({"title": ["A"]}))


if __name__ == "__main__":
    unittest.main()
