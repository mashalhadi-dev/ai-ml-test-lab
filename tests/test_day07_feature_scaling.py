import statistics
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day07_feature_scaling import (
    euclidean,
    fit_scaler,
    nearest_neighbor,
    transform,
)

X = [
    [22, 40000], [25, 50000], [28, 45000], [30, 60000],
    [52, 52000], [55, 51000], [58, 65000], [60, 58000],
]
Y = [0, 0, 0, 0, 1, 1, 1, 1]
QUERY = [26, 50900]  # 26 saal — asal class 0 (young group)


class TestScaler(unittest.TestCase):
    def test_scaled_columns_have_zero_mean_unit_std(self):
        means, stds = fit_scaler(X)
        scaled = transform(X, means, stds)
        for column in zip(*scaled):
            self.assertAlmostEqual(statistics.mean(column), 0.0, places=9)
            self.assertAlmostEqual(statistics.pstdev(column), 1.0, places=9)

    def test_scaler_uses_only_fit_data(self):
        # Day 01 leakage wali baat: means train ke hain, query ke nahi.
        means, _ = fit_scaler(X)
        self.assertAlmostEqual(means[0], 41.25)
        self.assertAlmostEqual(means[1], 52625.0)

    def test_constant_feature_does_not_crash(self):
        means, stds = fit_scaler([[1, 5], [2, 5], [3, 5]])
        scaled = transform([[2, 5]], means, stds)
        self.assertEqual(scaled[0][1], 0.0)  # constant feature: farq zero

    def test_empty_data_raises(self):
        with self.assertRaises(ValueError):
            fit_scaler([])


class TestScalingFixesPrediction(unittest.TestCase):
    def test_unscaled_income_dominates_and_misclassifies(self):
        # Bina scale: income ke 100 rupay age ke 29 saal ko hara dete
        # hain — 26 saal ka banda senior group mein chala jata hai.
        pred, idx = nearest_neighbor(X, Y, QUERY)
        self.assertEqual(pred, 1)
        self.assertEqual(X[idx], [55, 51000])

    def test_scaled_prediction_is_correct(self):
        means, stds = fit_scaler(X)
        pred, idx = nearest_neighbor(
            transform(X, means, stds), Y, transform([QUERY], means, stds)[0]
        )
        self.assertEqual(pred, 0)
        self.assertEqual(X[idx], [25, 50000])

    def test_euclidean_basics(self):
        self.assertEqual(euclidean([0, 0], [3, 4]), 5.0)
        self.assertEqual(euclidean([1, 2], [1, 2]), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            nearest_neighbor([[1, 2]], [0, 1], [1, 2])


if __name__ == "__main__":
    unittest.main()
