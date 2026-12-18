import statistics
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day01_data_leakage import fit_scaler, scale_correctly, scale_with_leakage


class TestDataLeakage(unittest.TestCase):
    def setUp(self):
        self.train = [10.0, 12.0, 14.0, 16.0]
        self.test = [100.0, 110.0]

    def test_correct_scaling_uses_train_statistics_only(self):
        scaled_train, _ = scale_correctly(self.train, self.test)
        # Train scaled with its own mean/std has mean 0.
        self.assertAlmostEqual(statistics.fmean(scaled_train), 0.0, places=9)

    def test_correct_scaling_keeps_test_far_from_train(self):
        _, scaled_test = scale_correctly(self.train, self.test)
        # Test values are far above the train range, so scaled values stay large.
        self.assertTrue(all(value > 10 for value in scaled_test))

    def test_leakage_shrinks_test_values(self):
        _, correct_test = scale_correctly(self.train, self.test)
        _, leaky_test = scale_with_leakage(self.train, self.test)
        # Leakage makes the test set look artificially close to the train set.
        self.assertLess(max(leaky_test), max(correct_test))

    def test_constant_values_raise(self):
        with self.assertRaises(ValueError):
            fit_scaler([5.0, 5.0, 5.0])


if __name__ == "__main__":
    unittest.main()
