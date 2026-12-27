import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day09_missing_values import (
    fit_fill_value,
    impute,
    known_values,
    mean,
    median,
    missing_indicator,
    variance,
)

# Do missing, ek 90 saal ka outlier. Asal values: 22, 24, 26, 28, 90.
TRAIN_AGES = [22, 24, None, 26, 28, None, 90]


class TestFitFillValue(unittest.TestCase):
    def test_mean_and_median_learned_from_known_values_only(self):
        # Mean 190/5 = 38 (90 ne kheench liya), median beech wali 26.
        self.assertEqual(fit_fill_value(TRAIN_AGES, "mean"), 38.0)
        self.assertEqual(fit_fill_value(TRAIN_AGES, "median"), 26.0)

    def test_median_is_the_default_and_ignores_the_outlier(self):
        self.assertEqual(fit_fill_value(TRAIN_AGES), 26.0)
        without_outlier = [22, 24, None, 26, 28, None, 30]
        self.assertEqual(fit_fill_value(without_outlier, "median"), 26.0)
        # Mean outlier ke baghair 26, us ke saath 38 — median nahi hila.
        self.assertEqual(fit_fill_value(without_outlier, "mean"), 26.0)

    def test_all_missing_raises_instead_of_guessing(self):
        with self.assertRaises(ValueError):
            fit_fill_value([None, None])

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            fit_fill_value(TRAIN_AGES, "mode")


class TestImputationEffects(unittest.TestCase):
    def test_zero_fill_drags_the_mean_down(self):
        # 0 ek asal value hai (newborn) — average 38 se gir kar 190/7.
        zero_filled = impute(TRAIN_AGES, 0)
        self.assertAlmostEqual(mean(zero_filled), 190 / 7)
        self.assertLess(mean(zero_filled), mean(known_values(TRAIN_AGES)))

    def test_mean_fill_preserves_mean_but_shrinks_variance(self):
        known = known_values(TRAIN_AGES)
        filled = impute(TRAIN_AGES, fit_fill_value(TRAIN_AGES, "mean"))
        self.assertAlmostEqual(mean(filled), mean(known))
        # Bhari values center par hain: variance 680 se 3400/7.
        self.assertAlmostEqual(variance(known), 680.0)
        self.assertAlmostEqual(variance(filled), 3400 / 7)
        self.assertLess(variance(filled), variance(known))

    def test_impute_only_touches_missing_positions(self):
        filled = impute(TRAIN_AGES, 26.0)
        self.assertEqual(filled, [22, 24, 26.0, 26, 28, 26.0, 90])
        self.assertEqual(len(filled), len(TRAIN_AGES))

    def test_fill_value_comes_from_train_not_test(self):
        # Test ka apna mean 65 hai, lekin bharna train ke median 26 se
        # hai — test se seekhna leakage hai (Day 01).
        test_ages = [60, None, 70]
        filled = impute(test_ages, fit_fill_value(TRAIN_AGES, "median"))
        self.assertEqual(filled, [60, 26.0, 70])


class TestMissingIndicator(unittest.TestCase):
    def test_indicator_marks_exactly_the_missing_positions(self):
        self.assertEqual(
            missing_indicator(TRAIN_AGES), [0, 0, 1, 0, 0, 1, 0]
        )

    def test_no_missing_means_all_zeros(self):
        self.assertEqual(missing_indicator([1, 2, 3]), [0, 0, 0])


class TestHelpers(unittest.TestCase):
    def test_median_of_even_count_averages_the_middle_two(self):
        self.assertEqual(median([10, 20, 30, 40]), 25.0)

    def test_empty_list_raises(self):
        with self.assertRaises(ValueError):
            mean([])
        with self.assertRaises(ValueError):
            median([])


if __name__ == "__main__":
    unittest.main()
