import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day03_overfitting import (
    compare_degrees,
    fit_polynomial,
    make_data,
    mse,
    predict,
    true_function,
)


class TestOverfitting(unittest.TestCase):
    def test_degree_one_recovers_true_pattern(self):
        # Noise ke bawajood seedhi line asal pattern (2x + 1) ke qareeb hai.
        xs, ys = make_data(200, seed=1)
        intercept, slope = fit_polynomial(xs, ys, degree=1)
        self.assertAlmostEqual(slope, 2.0, delta=0.3)
        self.assertAlmostEqual(intercept, 1.0, delta=0.3)

    def test_exact_fit_without_noise(self):
        # Noise na ho to degree 1 bilkul sahi coefficients deta hai.
        xs = [i / 10 for i in range(11)]
        ys = [true_function(x) for x in xs]
        coeffs = fit_polynomial(xs, ys, degree=1)
        self.assertAlmostEqual(mse(coeffs, xs, ys), 0.0, places=10)
        self.assertAlmostEqual(predict(coeffs, 0.5), 2.0, places=10)

    def test_higher_degree_lowers_train_error(self):
        results = dict((d, (tr, te)) for d, tr, te in compare_degrees())
        # Zyada flexible model train data ko hamesha behtar fit karta hai.
        self.assertLess(results[7][0], results[1][0])

    def test_higher_degree_raises_test_error(self):
        results = dict((d, (tr, te)) for d, tr, te in compare_degrees())
        # Lekin unseen data par wahi model bohat bura hai — overfitting.
        self.assertGreater(results[7][1], results[1][1] * 10)

    def test_best_test_error_is_simple_model(self):
        results = compare_degrees()
        best_degree = min(results, key=lambda row: row[2])[0]
        self.assertEqual(best_degree, 1)

    def test_too_few_points_raises(self):
        with self.assertRaises(ValueError):
            fit_polynomial([0.1, 0.2], [1.0, 2.0], degree=2)

    def test_negative_degree_raises(self):
        with self.assertRaises(ValueError):
            fit_polynomial([0.1, 0.2, 0.3], [1.0, 2.0, 3.0], degree=-1)

    def test_make_data_is_reproducible(self):
        self.assertEqual(make_data(10, seed=42), make_data(10, seed=42))


if __name__ == "__main__":
    unittest.main()
