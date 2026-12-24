import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from day06_cross_validation import (
    cross_validate,
    fit_centroids,
    kfold_indices,
    predict_centroid,
)

X = [1.0, 1.5, 2.0, 2.5, 3.0, 4.5, 5.5, 7.0, 7.5, 8.0,
     8.5, 9.0, 1.2, 8.8, 2.2, 7.8, 2.8, 7.2, 4.8, 5.2]
Y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
     1, 1, 0, 1, 0, 1, 0, 1, 0, 1]


class TestKFoldIndices(unittest.TestCase):
    def test_every_sample_tested_exactly_once(self):
        folds = kfold_indices(20, k=5, seed=42)
        tested = sorted(i for _, test in folds for i in test)
        self.assertEqual(tested, list(range(20)))

    def test_train_and_test_never_overlap(self):
        for train, test in kfold_indices(20, k=5, seed=42):
            self.assertFalse(set(train) & set(test))
            self.assertEqual(len(train) + len(test), 20)

    def test_uneven_n_still_covers_all(self):
        # 23 samples, 5 folds: sizes 5,5,5,4,4 — koi sample nahi bhoolta.
        folds = kfold_indices(23, k=5, seed=1)
        self.assertEqual(sorted(len(test) for _, test in folds),
                         [4, 4, 5, 5, 5])
        tested = sorted(i for _, test in folds for i in test)
        self.assertEqual(tested, list(range(23)))

    def test_same_seed_same_folds(self):
        self.assertEqual(kfold_indices(20, k=5, seed=7),
                         kfold_indices(20, k=5, seed=7))

    def test_no_shuffle_keeps_order(self):
        folds = kfold_indices(6, k=3, shuffle=False)
        self.assertEqual([test for _, test in folds],
                         [[0, 1], [2, 3], [4, 5]])

    def test_invalid_k_raises(self):
        with self.assertRaises(ValueError):
            kfold_indices(20, k=1)
        with self.assertRaises(ValueError):
            kfold_indices(3, k=5)


class TestCrossValidate(unittest.TestCase):
    def test_centroid_classifier_basics(self):
        centroids = fit_centroids([1.0, 3.0, 8.0, 10.0], [0, 0, 1, 1])
        self.assertEqual(centroids, {0: 2.0, 1: 9.0})
        self.assertEqual(predict_centroid(centroids, 4.0), 0)
        self.assertEqual(predict_centroid(centroids, 7.0), 1)

    def test_perfectly_separated_data_scores_one(self):
        X_easy = [1.0, 1.5, 2.0, 2.5, 8.0, 8.5, 9.0, 9.5, 1.2, 8.8]
        y_easy = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]
        result = cross_validate(X_easy, y_easy, k=5, seed=42)
        self.assertEqual(result["scores"], [1.0] * 5)
        self.assertEqual(result["mean"], 1.0)
        self.assertEqual(result["std"], 0.0)

    def test_overlap_data_mean_between_single_split_extremes(self):
        result = cross_validate(X, Y, k=5, seed=42)
        self.assertEqual(len(result["scores"]), 5)
        # Overlap walay samples kahin na kahin galat honge — mean 100%
        # nahi, lekin model asal mein acha hai, mean ooncha rahega.
        self.assertLess(result["mean"], 1.0)
        self.assertGreater(result["mean"], 0.7)
        self.assertGreaterEqual(result["std"], 0.0)

    def test_mean_is_average_of_scores(self):
        result = cross_validate(X, Y, k=4, seed=3)
        self.assertAlmostEqual(
            result["mean"], sum(result["scores"]) / len(result["scores"])
        )

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cross_validate([1.0, 2.0], [0], k=2)


if __name__ == "__main__":
    unittest.main()
