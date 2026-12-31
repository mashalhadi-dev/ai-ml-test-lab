"""Day 13 tests — regularization ka asar prove karo, guess nahi."""

import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "experiments"),
)

from day13_regularization import (  # noqa: E402
    TEST_X,
    TEST_Y,
    TRAIN_X,
    TRAIN_Y,
    TRUE_WEIGHT,
    mean_squared_error,
    ridge_weight,
)


class TestRegularization(unittest.TestCase):
    def test_no_penalty_overfits_noise(self):
        # lambda=0: weight 2.4 — asal 2 se door, noise yaad kar liya.
        w = ridge_weight(TRAIN_X, TRAIN_Y, lam=0.0)
        self.assertAlmostEqual(w, 2.4)
        self.assertGreater(abs(w - TRUE_WEIGHT), 0.3)

    def test_moderate_lambda_recovers_true_weight(self):
        # lambda=1.5: weight wapas asal 2 par aa gaya.
        w = ridge_weight(TRAIN_X, TRAIN_Y, lam=1.5)
        self.assertAlmostEqual(w, TRUE_WEIGHT)

    def test_weight_shrinks_as_lambda_grows(self):
        # Lambda jitna bara, weight utna chhota — hamesha, baghair ruke.
        weights = [
            ridge_weight(TRAIN_X, TRAIN_Y, lam=lam)
            for lam in (0.0, 0.5, 1.5, 7.5, 100.0)
        ]
        for bigger, smaller in zip(weights, weights[1:]):
            self.assertGreater(bigger, smaller)

    def test_huge_lambda_kills_the_model(self):
        # Boht bara lambda: weight zero ke qareeb, model seekhta nahi.
        w = ridge_weight(TRAIN_X, TRAIN_Y, lam=10000.0)
        self.assertLess(abs(w), 0.01)

    def test_regularization_trades_train_for_test(self):
        # Asal sauda: train MSE barha, lekin test MSE gir gaya.
        w_plain = ridge_weight(TRAIN_X, TRAIN_Y, lam=0.0)
        w_ridge = ridge_weight(TRAIN_X, TRAIN_Y, lam=1.5)
        self.assertGreater(
            mean_squared_error(TRAIN_X, TRAIN_Y, w_ridge),
            mean_squared_error(TRAIN_X, TRAIN_Y, w_plain),
        )
        self.assertLess(
            mean_squared_error(TEST_X, TEST_Y, w_ridge),
            mean_squared_error(TEST_X, TEST_Y, w_plain),
        )

    def test_too_much_lambda_hurts_test_too(self):
        # Hadd se zyada sazaa test par bhi nuqsan deti hai (underfitting).
        w_ridge = ridge_weight(TRAIN_X, TRAIN_Y, lam=1.5)
        w_over = ridge_weight(TRAIN_X, TRAIN_Y, lam=7.5)
        self.assertGreater(
            mean_squared_error(TEST_X, TEST_Y, w_over),
            mean_squared_error(TEST_X, TEST_Y, w_ridge),
        )

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            ridge_weight(TRAIN_X, TRAIN_Y, lam=-1.0)
        with self.assertRaises(ValueError):
            ridge_weight([], [], lam=1.0)
        with self.assertRaises(ValueError):
            ridge_weight([1.0], [1.0, 2.0], lam=1.0)
        with self.assertRaises(ValueError):
            mean_squared_error([], [], w=1.0)


if __name__ == "__main__":
    unittest.main()
