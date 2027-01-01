"""Day 14 tests — Pipeline train par fit, naye data par wohi numbers."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day14_pipelines import (
    TRAIN_X,
    TRAIN_Y,
    MedianImputer,
    Pipeline,
    StandardScaler,
)


class TestPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = Pipeline().fit(TRAIN_X, TRAIN_Y)

    def test_steps_learn_from_train_only(self) -> None:
        # Median [2, 4, 6] ka 4; imputed [2, 4, 4, 6] ka mean 4, std sqrt(2).
        self.assertEqual(self.pipe.imputer.median_, 4.0)
        self.assertEqual(self.pipe.scaler.mean_, 4.0)
        self.assertAlmostEqual(self.pipe.scaler.std_, math.sqrt(2))

    def test_prediction_follows_true_rule(self) -> None:
        # Asal qanoon y = 3x hai; pipeline ko wohi jawab dena chahiye.
        self.assertAlmostEqual(self.pipe.predict([8.0])[0], 24.0)
        self.assertAlmostEqual(self.pipe.predict([2.0])[0], 6.0)
        self.assertAlmostEqual(self.pipe.predict([0.0])[0], 0.0)

    def test_missing_value_at_predict_time_is_imputed(self) -> None:
        # Missing x median (4) se bharta hai, is liye jawab 3 * 4 = 12.
        self.assertAlmostEqual(self.pipe.predict([None])[0], 12.0)

    def test_test_data_does_not_change_fitted_numbers(self) -> None:
        # Leakage ka test: ajeeb test value ke baad bhi train numbers jamay rahen.
        before = (
            self.pipe.imputer.median_,
            self.pipe.scaler.mean_,
            self.pipe.scaler.std_,
            self.pipe.model.slope_,
        )
        self.pipe.predict([1000.0, None, -500.0])
        after = (
            self.pipe.imputer.median_,
            self.pipe.scaler.mean_,
            self.pipe.scaler.std_,
            self.pipe.model.slope_,
        )
        self.assertEqual(before, after)

    def test_predict_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            Pipeline().predict([1.0])

    def test_scaler_alone_cannot_handle_missing(self) -> None:
        # Tartib ki wajah: scaler se pehle imputer lazmi hai.
        with self.assertRaises(ValueError):
            StandardScaler().fit([2.0, None, 6.0])

    def test_imputer_rejects_all_missing(self) -> None:
        with self.assertRaises(ValueError):
            MedianImputer().fit([None, None])

    def test_refit_replaces_old_numbers(self) -> None:
        # Dobara fit matlab naye train numbers — purane yaad nahi rehte.
        self.pipe.fit([10.0, 20.0, 30.0], [30.0, 60.0, 90.0])
        self.assertEqual(self.pipe.scaler.mean_, 20.0)
        self.assertAlmostEqual(self.pipe.predict([40.0])[0], 120.0)


if __name__ == "__main__":
    unittest.main()
