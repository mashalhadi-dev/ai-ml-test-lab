import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day04_precision_recall import (
    accuracy,
    confusion_counts,
    f1_score,
    metrics,
    precision,
    predict_with_threshold,
    recall,
    threshold_sweep,
)


class TestPrecisionRecall(unittest.TestCase):
    def test_confusion_counts(self):
        counts = confusion_counts([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
        self.assertEqual(counts, {"tp": 2, "fp": 1, "tn": 1, "fn": 1})

    def test_accuracy_trap_on_imbalanced_data(self):
        # 5 spam, 95 normal; sab ko normal kehne par accuracy 95%
        # lekin recall 0 — model ne kuch pakda hi nahi.
        y_true = [1] * 5 + [0] * 95
        m = metrics(y_true, [0] * 100)
        self.assertAlmostEqual(m["accuracy"], 0.95)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["f1"], 0.0)

    def test_perfect_model_scores_one(self):
        y_true = [1, 0, 1, 0, 1]
        m = metrics(y_true, y_true)
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["recall"], 1.0)
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["accuracy"], 1.0)

    def test_precision_and_recall_values(self):
        # TP=2, FP=1, FN=1 -> precision 2/3, recall 2/3, F1 2/3.
        counts = confusion_counts([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
        self.assertAlmostEqual(precision(counts), 2 / 3)
        self.assertAlmostEqual(recall(counts), 2 / 3)
        self.assertAlmostEqual(f1_score(counts), 2 / 3)
        self.assertAlmostEqual(accuracy(counts), 3 / 5)

    def test_high_precision_low_recall(self):
        # Model sirf pakkay walay positive kehta hai: galat alarm
        # nahi, lekin aadhe positive choot jatay hain.
        y_true = [1, 1, 1, 1, 0, 0]
        y_pred = [1, 1, 0, 0, 0, 0]
        counts = confusion_counts(y_true, y_pred)
        self.assertEqual(precision(counts), 1.0)
        self.assertEqual(recall(counts), 0.5)

    def test_threshold_tradeoff(self):
        # Threshold sakht karne se recall girti hai aur precision
        # barhti hai — is example mein dono asar saaf nazar aate hain.
        y_true = [1] * 5 + [0] * 95
        scores = [0.95, 0.9, 0.8, 0.6, 0.4] + [0.7, 0.55, 0.3] + [0.1] * 92
        sweep = threshold_sweep(y_true, scores, (0.3, 0.5, 0.75, 0.92))
        precisions = [row[1] for row in sweep]
        recalls = [row[2] for row in sweep]
        self.assertEqual(recalls, sorted(recalls, reverse=True))
        self.assertLess(precisions[0], precisions[-1])
        self.assertEqual(sweep[2][1], 1.0)  # 0.75 par galat alarm zero
        self.assertAlmostEqual(sweep[2][2], 0.6)  # lekin 5 mein se 3 pakde

    def test_predict_with_threshold_boundary(self):
        # Score bilkul threshold ke barabar ho to positive mana jata hai.
        self.assertEqual(predict_with_threshold([0.5, 0.49, 0.9], 0.5), [1, 0, 1])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            confusion_counts([1, 0], [1])
        with self.assertRaises(ValueError):
            confusion_counts([], [])
        with self.assertRaises(ValueError):
            confusion_counts([1, 2], [1, 0])
        with self.assertRaises(ValueError):
            threshold_sweep([1, 0], [0.9], (0.5,))


if __name__ == "__main__":
    unittest.main()
