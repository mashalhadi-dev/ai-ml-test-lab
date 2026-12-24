"""Day 06 — Cross-Validation (k-fold).

Day 02 mein ek train/test split tha. Masla: ek hi split qismat par
munhasir hai — asaan test samples aa gaye to score phool gaya, mushkil
aa gaye to gir gaya. Ek number par bharosa matlab qismat par bharosa.

Cross-validation is ka hal hai:
- Data ko k barabar hisson (folds) mein baanto
- Har fold ek baar test banta hai, baqi k-1 train
- k scores ka mean = zyada bharosay wala andaza
- Scores ka phailao (std) batata hai ke result kitna stable hai

Har sample exactly ek baar test hota hai — na data zaya, na ek
lucky split ka dhoka.
"""

from __future__ import annotations

import random
import statistics


def kfold_indices(n: int, k: int = 5, seed: int = 42, shuffle: bool = True):
    """(train_idx, test_idx) ke k pairs wapas karo.

    Folds ke sizes zyada se zyada 1 se farq rakhte hain, taake n k se
    pura taqseem na ho to bhi koi sample reh na jaye.
    """
    if k < 2:
        raise ValueError("k kam az kam 2 hona chahiye.")
    if n < k:
        raise ValueError("Samples folds se kam hain — har fold khali nahi ho sakta.")
    indices = list(range(n))
    if shuffle:
        # Seed fix: har run mein wahi folds, result dobara paida ho sakta hai.
        random.Random(seed).shuffle(indices)
    folds = []
    base, extra = divmod(n, k)
    start = 0
    for fold in range(k):
        size = base + (1 if fold < extra else 0)
        test_idx = indices[start:start + size]
        train_idx = indices[:start] + indices[start + size:]
        folds.append((train_idx, test_idx))
        start += size
    return folds


def fit_centroids(X: list, y: list) -> dict:
    """Har class ka average point (centroid) — sab se saada classifier."""
    sums, counts = {}, {}
    for point, label in zip(X, y):
        sums[label] = sums.get(label, 0.0) + point
        counts[label] = counts.get(label, 0) + 1
    return {label: sums[label] / counts[label] for label in sums}


def predict_centroid(centroids: dict, point: float):
    """Sab se qareeb centroid wali class predict karo."""
    return min(centroids, key=lambda label: abs(point - centroids[label]))


def cross_validate(X: list, y: list, k: int = 5, seed: int = 42) -> dict:
    """k-fold CV chalao: har fold ki accuracy, mean aur std wapas karo."""
    if len(X) != len(y):
        raise ValueError("X aur y ki length barabar honi chahiye.")
    scores = []
    for train_idx, test_idx in kfold_indices(len(X), k=k, seed=seed):
        centroids = fit_centroids([X[i] for i in train_idx],
                                  [y[i] for i in train_idx])
        correct = sum(
            predict_centroid(centroids, X[i]) == y[i] for i in test_idx
        )
        scores.append(correct / len(test_idx))
    return {
        "scores": scores,
        "mean": statistics.mean(scores),
        # pstdev: yehi k scores hamari poori kahani hain, sample nahi.
        "std": statistics.pstdev(scores),
    }


if __name__ == "__main__":
    # Do clusters: class 0 chhoti values, class 1 bari — lekin darmiyan
    # mein overlap hai (4.5 aur 5.5), wahi asal mushkil samples hain.
    X = [1.0, 1.5, 2.0, 2.5, 3.0, 4.5, 5.5, 7.0, 7.5, 8.0,
         8.5, 9.0, 1.2, 8.8, 2.2, 7.8, 2.8, 7.2, 4.8, 5.2]
    y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
         1, 1, 0, 1, 0, 1, 0, 1, 0, 1]

    # Ek hi split: aakhri 4 samples test — qismat se sab sahi, 100%.
    # Sirf ye dekha hota to model perfect lagta, halanke overlap hai.
    centroids = fit_centroids(X[:16], y[:16])
    single = sum(
        predict_centroid(centroids, X[i]) == y[i] for i in range(16, 20)
    ) / 4
    print(f"Ek hi split ki accuracy: {single:.0%} (sirf 4 test samples)")

    result = cross_validate(X, y, k=5, seed=42)
    print("\n5-fold cross-validation:")
    for fold, score in enumerate(result["scores"], start=1):
        print(f"  Fold {fold}: {score:.0%}")
    print(f"  Mean: {result['mean']:.1%}  Std: {result['std']:.1%}")
    print(
        "\nEk split ne qismat dikhayi; CV ne har sample ko ek baar test "
        "kar ke asal tasveer di — mean ke saath std bhi, taake pata "
        "chale result kitna stable hai."
    )
