import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day11_bias_variance import (
    bias_variance,
    fit_polynomial,
    predict,
    true_function,
)


class TestPolynomialFit(unittest.TestCase):
    def test_noiseless_quadratic_recovers_exact_coefficients(self):
        xs = [-1.0 + 0.2 * i for i in range(11)]
        ys = [true_function(x) for x in xs]
        coefficients = fit_polynomial(xs, ys, degree=2)
        # y = 0 + 0x + 1x^2 — bina noise ke fit bilkul asal hai.
        self.assertAlmostEqual(coefficients[0], 0.0, places=6)
        self.assertAlmostEqual(coefficients[1], 0.0, places=6)
        self.assertAlmostEqual(coefficients[2], 1.0, places=6)
        self.assertAlmostEqual(predict(coefficients, 0.5), 0.25, places=6)


class TestBiasVarianceTradeoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {degree: bias_variance(degree) for degree in (1, 2, 9)}

    def test_straight_line_has_high_bias(self):
        # Degree 1 curve ko pakar nahi sakti; degree 2 ki shakal asal
        # jaisi hai, is liye us ka bias taqreeban zero hai.
        self.assertGreater(
            self.results[1]["bias_squared"],
            10 * self.results[2]["bias_squared"],
        )
        self.assertLess(self.results[2]["bias_squared"], 0.001)

    def test_flexible_model_has_high_variance(self):
        # Degree 9 har training set ke noise ko pattern samajhta hai,
        # is liye us ki predictions degree 2 se kahin zyada hilti hain.
        self.assertGreater(
            self.results[9]["variance"],
            3 * self.results[2]["variance"],
        )

    def test_middle_degree_wins_on_total_error(self):
        # Na sab se saada, na sab se complex — tawazun jeet-ta hai.
        self.assertLess(
            self.results[2]["total_error"], self.results[1]["total_error"]
        )
        self.assertLess(
            self.results[2]["total_error"], self.results[9]["total_error"]
        )

    def test_total_error_is_bias_plus_variance_plus_noise(self):
        for result in self.results.values():
            self.assertAlmostEqual(
                result["total_error"],
                result["bias_squared"] + result["variance"] + result["noise"],
            )
            # Noise sigma=0.3 hai, is liye irreducible error 0.09 hai —
            # ye hissa koi model khatam nahi kar sakta.
            self.assertAlmostEqual(result["noise"], 0.09)

    def test_same_seed_gives_same_result(self):
        self.assertEqual(bias_variance(2), bias_variance(2))


class TestValidation(unittest.TestCase):
    def test_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            fit_polynomial([0.0, 1.0], [0.0, 1.0], degree=-1)
        with self.assertRaises(ValueError):
            fit_polynomial([0.0, 1.0], [0.0], degree=1)
        with self.assertRaises(ValueError):
            bias_variance(2, trials=1)
        with self.assertRaises(ValueError):
            bias_variance(2, noise=-0.1)


if __name__ == "__main__":
    unittest.main()
