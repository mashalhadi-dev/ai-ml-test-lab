"""Day 15 tests — Kharab rows wajah ke saath rukti hain, saaf guzarti hain."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day15_data_validation import ROWS, mean_income, validate_rows


class TestDataValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.report = validate_rows(ROWS)

    def test_clean_rows_pass_in_order(self) -> None:
        self.assertEqual([r["id"] for r in self.report.clean], [1, 2, 3, 4])

    def test_each_bad_row_stops_with_its_reason(self) -> None:
        # Har kharab row ek alag wajah se rukti hai — wajah chhupti nahi.
        reasons = {
            row["id"]: rs for row, rs in self.report.quarantined if row["id"] != 2
        }
        self.assertEqual(reasons[5], ["age_out_of_range"])
        self.assertEqual(reasons[6], ["income_negative"])
        self.assertEqual(reasons[7], ["age_not_a_number"])
        self.assertEqual(reasons[8], ["income_not_a_number"])
        self.assertEqual(reasons[9], ["city_not_allowed"])
        # Duplicate id wali row aakhri hai aur usi wajah se ruki hai.
        last_row, last_reasons = self.report.quarantined[-1]
        self.assertEqual(last_row["id"], 2)
        self.assertEqual(last_reasons, ["duplicate_id"])
        self.assertEqual(len(self.report.quarantined), 6)

    def test_clean_statistics_use_only_clean_rows(self) -> None:
        # (50000 + 60000 + 70000 + 80000) / 4 = 65000.
        self.assertEqual(mean_income(self.report.clean), 65000.0)

    def test_missing_field_is_reported_by_name(self) -> None:
        report = validate_rows([{"id": 1, "age": 25, "city": "Lahore"}])
        self.assertEqual(report.clean, [])
        self.assertEqual(report.quarantined[0][1], ["missing:income"])

    def test_bool_is_not_a_number(self) -> None:
        # Python mein True == 1 hai, lekin age=True asal age nahi.
        row = {"id": 1, "age": True, "income": 50000, "city": "Lahore"}
        report = validate_rows([row])
        self.assertEqual(report.quarantined[0][1], ["age_not_a_number"])

    def test_nan_and_infinity_are_rejected(self) -> None:
        for bad in (math.nan, math.inf):
            row = {"id": 1, "age": 25, "income": bad, "city": "Lahore"}
            report = validate_rows([row])
            self.assertEqual(report.clean, [])
            self.assertEqual(
                report.quarantined[0][1], ["income_not_a_number"]
            )

    def test_age_boundaries_are_inclusive(self) -> None:
        for age in (0, 120):
            row = {"id": 1, "age": age, "income": 0, "city": "Karachi"}
            self.assertEqual(len(validate_rows([row]).clean), 1)
        row = {"id": 1, "age": 121, "income": 0, "city": "Karachi"}
        self.assertEqual(
            validate_rows([row]).quarantined[0][1], ["age_out_of_range"]
        )

    def test_quarantined_row_does_not_block_a_later_clean_id(self) -> None:
        # Pehli row id=1 ke saath kharab hai; baad wali saaf id=1
        # duplicate nahi kehlaegi, kyunke pehli clean hui hi nahi.
        rows = [
            {"id": 1, "age": -5, "income": 50000, "city": "Lahore"},
            {"id": 1, "age": 25, "income": 50000, "city": "Lahore"},
        ]
        report = validate_rows(rows)
        self.assertEqual([r["id"] for r in report.clean], [1])
        self.assertEqual(len(report.quarantined), 1)

    def test_multiple_problems_are_all_reported(self) -> None:
        # Ek row mein do kharabiyan hon to dono wajahen milti hain.
        row = {"id": 1, "age": 200, "income": -5, "city": "Lahore"}
        report = validate_rows([row])
        self.assertEqual(
            report.quarantined[0][1],
            ["age_out_of_range", "income_negative"],
        )


if __name__ == "__main__":
    unittest.main()
