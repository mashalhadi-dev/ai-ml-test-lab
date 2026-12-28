import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day10_class_imbalance import (
    accuracy,
    balanced_accuracy,
    class_counts,
    class_weights,
    majority_label,
    oversample,
    recall_per_class,
    undersample,
)

# 100 transactions: 95 asal (0), 5 fraud (1).
Y_TRUE = [0] * 95 + [1] * 5


class TestMajorityTrap(unittest.TestCase):
    def test_always_majority_gets_95_percent_accuracy(self):
        lazy_pred = [majority_label(Y_TRUE)] * len(Y_TRUE)
        self.assertEqual(majority_label(Y_TRUE), 0)
        self.assertAlmostEqual(accuracy(Y_TRUE, lazy_pred), 0.95)

    def test_but_catches_no_fraud_and_balanced_accuracy_exposes_it(self):
        lazy_pred = [0] * len(Y_TRUE)
        self.assertEqual(recall_per_class(Y_TRUE, lazy_pred), {0: 1.0, 1: 0.0})
        # Balanced accuracy 50% — coin toss, 95% wala dhoka khatam.
        self.assertAlmostEqual(balanced_accuracy(Y_TRUE, lazy_pred), 0.5)

    def test_catching_fraud_lowers_accuracy_but_raises_balanced(self):
        # 4/5 fraud pakray, 5 asal par jhoota alarm: 90+4 = 94 sahi.
        better_pred = [1] * 5 + [0] * 90 + [1] * 4 + [0]
        self.assertAlmostEqual(accuracy(Y_TRUE, better_pred), 0.94)
        self.assertLess(accuracy(Y_TRUE, better_pred), 0.95)
        # (90/95 + 4/5) / 2 = 0.8737 — sust model ke 0.5 se boht behtar.
        self.assertAlmostEqual(
            balanced_accuracy(Y_TRUE, better_pred), (90 / 95 + 4 / 5) / 2
        )


class TestClassWeights(unittest.TestCase):
    def test_rare_class_gets_proportionally_heavier_weight(self):
        weights = class_weights(Y_TRUE)
        # 100/(2*95) aur 100/(2*5) = 10 — fraud ki ghalti 19 guna mehngi.
        self.assertAlmostEqual(weights[0], 100 / 190)
        self.assertAlmostEqual(weights[1], 10.0)
        self.assertAlmostEqual(weights[1] / weights[0], 19.0)

    def test_balanced_data_gives_weight_one_to_everyone(self):
        self.assertEqual(class_weights([0, 0, 1, 1]), {0: 1.0, 1: 1.0})


class TestResampling(unittest.TestCase):
    def test_oversample_balances_by_copying_minority(self):
        rows = list(range(100))
        new_rows, new_labels = oversample(rows, Y_TRUE)
        self.assertEqual(class_counts(new_labels), {0: 95, 1: 95})
        self.assertEqual(len(new_rows), 190)
        # Copies sirf asal fraud rows (95..99) ki hain, nayi rows nahi.
        fraud_copies = [row for row, lab in zip(new_rows, new_labels) if lab == 1]
        self.assertTrue(all(95 <= row <= 99 for row in fraud_copies))

    def test_oversample_is_deterministic_with_seed(self):
        rows = list(range(100))
        self.assertEqual(oversample(rows, Y_TRUE), oversample(rows, Y_TRUE))

    def test_undersample_balances_by_dropping_majority(self):
        rows = list(range(100))
        new_rows, new_labels = undersample(rows, Y_TRUE)
        self.assertEqual(class_counts(new_labels), {0: 5, 1: 5})
        # 90 asal rows zaya — yahi undersampling ki qeemat hai.
        self.assertEqual(len(new_rows), 10)

    def test_already_balanced_data_is_unchanged_in_size(self):
        rows, labels = [10, 20, 30, 40], [0, 0, 1, 1]
        self.assertEqual(len(oversample(rows, labels)[1]), 4)
        self.assertEqual(len(undersample(rows, labels)[1]), 4)


class TestValidation(unittest.TestCase):
    def test_empty_or_mismatched_input_raises(self):
        with self.assertRaises(ValueError):
            class_counts([])
        with self.assertRaises(ValueError):
            accuracy([0, 1], [0])
        with self.assertRaises(ValueError):
            oversample([1, 2], [0])
        with self.assertRaises(ValueError):
            undersample([], [])


if __name__ == "__main__":
    unittest.main()
