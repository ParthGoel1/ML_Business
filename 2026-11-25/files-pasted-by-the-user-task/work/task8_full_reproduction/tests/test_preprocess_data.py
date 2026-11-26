"""Small regression checks for parsing hazards using the downloaded source."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess_data import RAW, inspect_tables, select_table, clean_returns


class ParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines, cls.tables = inspect_tables(RAW / "49_Industry_Portfolios.csv")
        cls.table = select_table(cls.tables, "Average Value Weighted Returns -- Monthly", 6)

    def short_table(self):
        table = deepcopy(self.table)
        table["records"] = table["records"][:3]
        return table

    def test_metadata_lines_do_not_shift_selection(self):
        text = "Additional metadata\n\n" + "\n".join(self.lines)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shifted.csv"
            path.write_text(text)
            _, tables = inspect_tables(path)
        shifted = select_table(tables, self.table["title"], 6)
        self.assertEqual(shifted["records"], self.table["records"])

    def test_weighting_and_frequency_are_selected_explicitly(self):
        annual = select_table(self.tables, "Average Value Weighted Returns -- Annual", 4)
        equal = select_table(self.tables, "Average Equal Weighted Returns -- Monthly", 6)
        self.assertNotEqual(annual["records"], self.table["records"])
        self.assertNotEqual(equal["records"], self.table["records"])

    def test_both_sentinels_and_units(self):
        table = self.short_table()
        table["records"][0][1] = "-999"
        _, frame = clean_returns(table)
        self.assertTrue(pd.isna(frame.iloc[0, 0]))
        self.assertTrue(pd.isna(frame.iloc[0]["Soda"]))
        self.assertEqual(frame.index[0], pd.Timestamp("1926-07-31"))
        self.assertAlmostEqual(frame.iloc[1, 0], float(table["records"][1][1]) / 100)

    def test_duplicate_dates_rejected(self):
        table = self.short_table()
        table["records"][1][0] = table["records"][0][0]
        with self.assertRaisesRegex(ValueError, "Duplicate dates"):
            clean_returns(table)

    def test_invalid_dates_and_non_numeric_values_rejected(self):
        table = self.short_table()
        table["records"][0][0] = "192613"
        with self.assertRaises(ValueError):
            clean_returns(table)
        table = self.short_table()
        table["records"][0][1] = "not a return"
        with self.assertRaises(ValueError):
            clean_returns(table)

    def test_dates_sorted_without_losing_rows(self):
        table = self.short_table()
        table["records"].reverse()
        _, frame = clean_returns(table)
        self.assertEqual(len(frame), 3)
        self.assertTrue(frame.index.is_monotonic_increasing)

    def test_ambiguous_table_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected one"):
            select_table([self.table, self.table], self.table["title"], 6)


if __name__ == "__main__":
    unittest.main()
