import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day05_confusion_matrix import (
    accuracy_from_matrix,
    confusion_matrix,
    format_matrix,
    most_confused_pair,
    per_class_metrics,
    row_normalized,
)

Y_TRUE = ["cat"] * 10 + ["dog"] * 10 + ["bird"] * 10
Y_PRED = (
    ["cat"] * 8 + ["dog"] * 2
    + ["cat"] + ["dog"] * 7 + ["bird"] * 2
    + ["dog"] * 3 + ["bird"] * 7
)


class TestConfusionMatrix(unittest.TestCase):
    def test_matrix_counts_rows_true_cols_pred(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        self.assertEqual(labels, ["bird", "cat", "dog"])
        # bird row: 7 bird, 0 cat, 3 dog — sorted label order mein.
        self.assertEqual(matrix[labels.index("bird")], [7, 0, 3])
        self.assertEqual(matrix[labels.index("cat")], [0, 8, 2])
        self.assertEqual(matrix[labels.index("dog")], [2, 1, 7])

    def test_explicit_label_order_is_kept(self):
        labels, matrix = confusion_matrix(
            Y_TRUE, Y_PRED, labels=["cat", "dog", "bird"]
        )
        self.assertEqual(labels, ["cat", "dog", "bird"])
        self.assertEqual(matrix[2], [0, 3, 7])  # bird: 3 dog, 7 bird

    def test_accuracy_from_diagonal(self):
        _, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        self.assertAlmostEqual(accuracy_from_matrix(matrix), 22 / 30)

    def test_perfect_model_is_diagonal_only(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_TRUE)
        self.assertEqual(accuracy_from_matrix(matrix), 1.0)
        self.assertIsNone(most_confused_pair(labels, matrix))

    def test_most_confused_pair_finds_bird_as_dog(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        self.assertEqual(most_confused_pair(labels, matrix), ("bird", "dog", 3))

    def test_row_normalized_rows_sum_to_one(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        normalized = row_normalized(matrix)
        for row in normalized:
            self.assertAlmostEqual(sum(row), 1.0)
        bird_row = normalized[labels.index("bird")]
        self.assertAlmostEqual(bird_row[labels.index("dog")], 0.3)

    def test_per_class_metrics(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        metrics = per_class_metrics(labels, matrix)
        # dog: 7 sahi, predictions kul 12 (2 cat + 7 dog + 3 bird).
        self.assertAlmostEqual(metrics["dog"]["precision"], 7 / 12)
        self.assertAlmostEqual(metrics["dog"]["recall"], 0.7)
        self.assertEqual(metrics["bird"]["support"], 10)
        # cat ki recall sab se achi, bird/dog peeche — yahi signal hai.
        self.assertGreater(metrics["cat"]["recall"], metrics["bird"]["recall"])

    def test_class_never_predicted_has_zero_precision(self):
        labels, matrix = confusion_matrix(
            ["a", "b", "b"], ["a", "a", "a"], labels=["a", "b"]
        )
        metrics = per_class_metrics(labels, matrix)
        self.assertEqual(metrics["b"]["precision"], 0.0)
        self.assertEqual(metrics["b"]["recall"], 0.0)

    def test_format_matrix_mentions_labels(self):
        labels, matrix = confusion_matrix(Y_TRUE, Y_PRED)
        text = format_matrix(labels, matrix)
        for label in labels:
            self.assertIn(label, text)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            confusion_matrix(["cat"], ["cat", "dog"])
        with self.assertRaises(ValueError):
            confusion_matrix([], [])
        with self.assertRaises(ValueError):
            confusion_matrix(["cat"], ["fish"], labels=["cat", "dog"])
        with self.assertRaises(ValueError):
            accuracy_from_matrix([[0, 0], [0, 0]])


if __name__ == "__main__":
    unittest.main()
