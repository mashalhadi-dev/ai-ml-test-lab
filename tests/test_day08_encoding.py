import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day08_encoding import (
    euclidean,
    fit_categories,
    label_encode,
    one_hot_encode,
    ordinal_encode,
)

TRAIN_CITIES = ["Lahore", "Karachi", "Talagang", "Lahore", "Karachi"]
CATEGORIES = ["Karachi", "Lahore", "Talagang"]  # sorted tartib


class TestFitCategories(unittest.TestCase):
    def test_categories_come_from_train_sorted_and_unique(self):
        self.assertEqual(fit_categories(TRAIN_CITIES), CATEGORIES)

    def test_empty_data_raises(self):
        with self.assertRaises(ValueError):
            fit_categories([])


class TestLabelEncodingLies(unittest.TestCase):
    def test_label_encoding_invents_order_and_distance(self):
        labels = {
            city: label_encode([city], CATEGORIES)[0] for city in CATEGORIES
        }
        self.assertEqual(labels, {"Karachi": 0, "Lahore": 1, "Talagang": 2})
        # Jhoota faasla: Karachi-Talagang dugna, Lahore-Talagang ek —
        # halanke nominal shehron mein koi faasla hota hi nahi.
        self.assertEqual(abs(labels["Karachi"] - labels["Talagang"]), 2)
        self.assertEqual(abs(labels["Lahore"] - labels["Talagang"]), 1)

    def test_label_encoding_rejects_unknown_category(self):
        with self.assertRaises(ValueError):
            label_encode(["Islamabad"], CATEGORIES)


class TestOneHotEncoding(unittest.TestCase):
    def test_each_row_has_exactly_one_hot_position(self):
        rows = one_hot_encode(TRAIN_CITIES, CATEGORIES)
        self.assertEqual(len(rows), len(TRAIN_CITIES))
        for row in rows:
            self.assertEqual(len(row), len(CATEGORIES))
            self.assertEqual(sum(row), 1)

    def test_known_categories_map_to_their_own_column(self):
        self.assertEqual(one_hot_encode(["Karachi"], CATEGORIES), [[1, 0, 0]])
        self.assertEqual(one_hot_encode(["Lahore"], CATEGORIES), [[0, 1, 0]])
        self.assertEqual(one_hot_encode(["Talagang"], CATEGORIES), [[0, 0, 1]])

    def test_all_pairs_are_equally_far(self):
        # One-hot mein koi jora qareeb ya door nahi — sab sqrt(2).
        vectors = {
            city: one_hot_encode([city], CATEGORIES)[0] for city in CATEGORIES
        }
        for first in CATEGORIES:
            for second in CATEGORIES:
                if first < second:
                    self.assertAlmostEqual(
                        euclidean(vectors[first], vectors[second]),
                        math.sqrt(2),
                    )

    def test_unseen_category_gives_all_zero_row_not_crash(self):
        # Test mein naya sheher: shape wahi, row all-zero.
        self.assertEqual(
            one_hot_encode(["Islamabad"], CATEGORIES), [[0, 0, 0]]
        )


class TestOrdinalEncoding(unittest.TestCase):
    def test_ordinal_preserves_real_order(self):
        # Size mein tartib asal hai: S < M < L, is liye number sach hai.
        self.assertEqual(ordinal_encode(["S", "M", "L"], ["S", "M", "L"]),
                         [0, 1, 2])
        self.assertEqual(ordinal_encode(["S", "L", "M"], ["S", "M", "L"]),
                         [0, 2, 1])


if __name__ == "__main__":
    unittest.main()
