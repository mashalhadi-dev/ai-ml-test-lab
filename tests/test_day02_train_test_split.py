import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day02_train_test_split import stratified_split, train_test_split


class TestTrainTestSplit(unittest.TestCase):
    def setUp(self):
        self.data = list(range(100))
        self.labels = ["pass"] * 80 + ["fail"] * 20

    def test_split_sizes_follow_ratio(self):
        train, test = train_test_split(self.data, test_ratio=0.2, seed=42)
        self.assertEqual(len(test), 20)
        self.assertEqual(len(train), 80)

    def test_no_overlap_and_full_coverage(self):
        train, test = train_test_split(self.data, test_ratio=0.2, seed=42)
        # Koi row dono mein nahi, aur koi row ghayab bhi nahi.
        self.assertEqual(set(train) & set(test), set())
        self.assertEqual(sorted(train + test), self.data)

    def test_same_seed_gives_same_split(self):
        first = train_test_split(self.data, test_ratio=0.2, seed=7)
        second = train_test_split(self.data, test_ratio=0.2, seed=7)
        self.assertEqual(first, second)

    def test_different_seed_gives_different_split(self):
        _, test_a = train_test_split(self.data, test_ratio=0.2, seed=1)
        _, test_b = train_test_split(self.data, test_ratio=0.2, seed=2)
        self.assertNotEqual(sorted(test_a), sorted(test_b))

    def test_original_data_not_mutated(self):
        original = list(self.data)
        train_test_split(self.data, test_ratio=0.2, seed=42)
        self.assertEqual(self.data, original)

    def test_invalid_ratio_raises(self):
        for ratio in (0, 1, -0.5, 1.5):
            with self.assertRaises(ValueError):
                train_test_split(self.data, test_ratio=ratio)

    def test_stratified_keeps_class_proportion(self):
        _, _, train_labels, test_labels = stratified_split(
            self.data, self.labels, test_ratio=0.2, seed=42
        )
        # 80/20 ka ratio test mein bhi: 16 pass, 4 fail.
        self.assertEqual(test_labels.count("pass"), 16)
        self.assertEqual(test_labels.count("fail"), 4)
        self.assertEqual(train_labels.count("pass"), 64)
        self.assertEqual(train_labels.count("fail"), 16)

    def test_stratified_no_overlap(self):
        train, test, _, _ = stratified_split(
            self.data, self.labels, test_ratio=0.2, seed=42
        )
        self.assertEqual(set(train) & set(test), set())
        self.assertEqual(sorted(train + test), self.data)


if __name__ == "__main__":
    unittest.main()
