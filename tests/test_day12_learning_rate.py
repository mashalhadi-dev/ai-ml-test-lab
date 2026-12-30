"""Day 12 tests — learning rate ke asar ko prove karo, guess nahi."""

import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "experiments"),
)

from day12_learning_rate import (  # noqa: E402
    TARGET,
    gradient,
    gradient_descent,
    loss,
    steps_to_reach,
)


class TestLearningRate(unittest.TestCase):
    def test_loss_and_gradient_at_target(self):
        # Sahi jawab par loss zero aur gradient zero — rukne ki jagah.
        self.assertEqual(loss(TARGET), 0.0)
        self.assertEqual(gradient(TARGET), 0.0)

    def test_small_rate_is_slow(self):
        # lr=0.01: 50 qadam baad bhi manzil se 1 se zyada door.
        final_w = gradient_descent(learning_rate=0.01, steps=50)[-1]
        self.assertGreater(abs(final_w - TARGET), 1.0)

    def test_good_rate_converges(self):
        # lr=0.1: 50 qadam mein manzil ke boht qareeb, loss taqreeban zero.
        final_w = gradient_descent(learning_rate=0.1, steps=50)[-1]
        self.assertLess(abs(final_w - TARGET), 0.001)
        self.assertLess(loss(final_w), 1e-6)

    def test_half_rate_lands_in_one_step(self):
        # lr=0.5 par factor (1 - 2*0.5) = 0 — ek qadam, seedha manzil.
        history = gradient_descent(learning_rate=0.5, steps=1)
        self.assertAlmostEqual(history[-1], TARGET)

    def test_rate_one_oscillates_forever(self):
        # lr=1.0: w 0 aur 6 ke darmiyan dolta rehta hai, loss hamesha 9.
        history = gradient_descent(learning_rate=1.0, steps=10)
        for w in history:
            self.assertAlmostEqual(loss(w), 9.0)

    def test_large_rate_diverges(self):
        # lr=1.1: loss har qadam barhta hai — seekhna nahi, phatna hai.
        history = gradient_descent(learning_rate=1.1, steps=10)
        self.assertGreater(loss(history[-1]), loss(history[0]) * 10)

    def test_steps_to_reach_orders_rates(self):
        # Bari (munasib) rate kam qadam leti hai; diverge wali kabhi nahi.
        slow = steps_to_reach(learning_rate=0.01)
        fast = steps_to_reach(learning_rate=0.1)
        self.assertIsNotNone(slow)
        self.assertIsNotNone(fast)
        self.assertGreater(slow, fast)
        self.assertIsNone(steps_to_reach(learning_rate=1.1, max_steps=100))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            gradient_descent(learning_rate=0.0)
        with self.assertRaises(ValueError):
            gradient_descent(learning_rate=-0.1)
        with self.assertRaises(ValueError):
            gradient_descent(steps=-1)
        with self.assertRaises(ValueError):
            steps_to_reach(tolerance=0.0)


if __name__ == "__main__":
    unittest.main()
