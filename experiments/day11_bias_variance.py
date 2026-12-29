"""Day 11 — Bias-variance tradeoff (model zyada saada ya zyada tez?).

Har model ki ghalti teen hisson mein bantti hai:

    total error = bias^2 + variance + irreducible noise

- Bias: model itna saada hai ke asal pattern pakar hi nahi sakta.
  Seedhi line (degree 1) curve y = x^2 ko kabhi sahi nahi bata
  sakti — data jitna bhi de do, ye ghalti rehti hai (underfitting).
- Variance: model itna flexible hai ke har naye training set ke
  noise ko bhi pattern samajh kar seekh leta hai. Training data
  badlo to predictions boht badal jati hain (overfitting, Day 03).
- Irreducible noise: data mein mojood woh shor jo koi model khatam
  nahi kar sakta, chahe kitna hi acha ho.

Is experiment mein asal function y = x^2 hai. Har dafa naya noisy
training set banate hain (200 dafa), mukhtalif degree ke polynomial
fit karte hain, aur har degree ka bias^2 aur variance alag alag
naapte hain. Degree barhne se bias girta hai lekin variance barhta
hai — sab se acha model woh hai jahan dono ka majmua sab se kam ho,
na sab se saada, na sab se complex.
"""

from __future__ import annotations

import random


def true_function(x: float) -> float:
    """Asal pattern jo model ko seekhna hai: y = x^2."""
    return x * x


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination (partial pivot) se linear system hal karo."""
    n = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("System hal nahi ho sakta (singular matrix).")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(col + 1, n):
            factor = rows[r][col] / rows[col][col]
            for c in range(col, n + 1):
                rows[r][c] -= factor * rows[col][c]
    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        known = sum(rows[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = (rows[i][n] - known) / rows[i][i]
    return solution


def fit_polynomial(xs: list[float], ys: list[float], degree: int) -> list[float]:
    """Least squares polynomial fit; coefficients [c0, c1, ..., c_degree].

    Normal equations bana kar hal karte hain — sirf standard library,
    koi numpy nahi, taake har qadam nazar aaye.
    """
    if degree < 0:
        raise ValueError("Degree manfi nahi ho sakti.")
    if len(xs) != len(ys) or len(xs) <= degree:
        raise ValueError("Points degree se zyada aur barabar tadaad mein hon.")
    size = degree + 1
    matrix = [
        [sum(x ** (i + j) for x in xs) for j in range(size)]
        for i in range(size)
    ]
    vector = [
        sum(y * x ** i for x, y in zip(xs, ys)) for i in range(size)
    ]
    return _solve(matrix, vector)


def predict(coefficients: list[float], x: float) -> float:
    """Polynomial ki prediction ek x par."""
    return sum(c * x ** i for i, c in enumerate(coefficients))


def bias_variance(
    degree: int,
    trials: int = 200,
    seed: int = 42,
    noise: float = 0.3,
    n_train: int = 20,
) -> dict:
    """Ek degree ka bias^2, variance aur total error naapo.

    Har trial mein wahi x points par naya noise daal kar model fit
    karte hain. Bias^2 = average prediction asal function se kitni
    door hai; variance = predictions trial se trial kitni hilti
    hain; noise = data ka woh shor jo khatam nahi ho sakta.
    """
    if trials < 2:
        raise ValueError("Variance naapne ke liye kam az kam 2 trials chahiye.")
    if noise < 0:
        raise ValueError("Noise manfi nahi ho sakta.")
    rng = random.Random(seed)
    train_xs = [-1.0 + 2.0 * i / (n_train - 1) for i in range(n_train)]
    test_xs = [-1.0 + 2.0 * i / 20 for i in range(21)]

    # predictions[trial][test point]
    predictions = []
    for _ in range(trials):
        train_ys = [
            true_function(x) + rng.gauss(0.0, noise) for x in train_xs
        ]
        coefficients = fit_polynomial(train_xs, train_ys, degree)
        predictions.append([predict(coefficients, x) for x in test_xs])

    bias_squared = 0.0
    variance = 0.0
    for j, x in enumerate(test_xs):
        column = [trial[j] for trial in predictions]
        mean_prediction = sum(column) / trials
        bias_squared += (mean_prediction - true_function(x)) ** 2
        variance += sum((p - mean_prediction) ** 2 for p in column) / trials
    bias_squared /= len(test_xs)
    variance /= len(test_xs)
    irreducible = noise ** 2
    return {
        "degree": degree,
        "bias_squared": bias_squared,
        "variance": variance,
        "noise": irreducible,
        "total_error": bias_squared + variance + irreducible,
    }


if __name__ == "__main__":
    print("Asal function y = x^2, 200 noisy training sets, noise sigma=0.3\n")
    print(f"{'degree':>6} {'bias^2':>10} {'variance':>10} "
          f"{'noise':>8} {'total':>10}")
    results = {}
    for degree in (0, 1, 2, 5, 9):
        result = bias_variance(degree)
        results[degree] = result
        print(f"{degree:>6} {result['bias_squared']:>10.4f} "
              f"{result['variance']:>10.4f} {result['noise']:>8.4f} "
              f"{result['total_error']:>10.4f}")

    print("\nDegree 1 (seedhi line): bias zyada — curve pakar hi nahi sakti.")
    print("Degree 2 (asal shakal): bias taqreeban zero, variance kam.")
    print("Degree 9: bias zero ke qareeb, lekin variance 3 guna se zyada —")
    print("har naye training set par predictions boht hilti hain.")
    best = min(results.values(), key=lambda r: r["total_error"])
    print(f"\nSab se kam total error degree {best['degree']} ka hai "
          f"({best['total_error']:.4f}) — na sab se saada, na sab se complex.")
    print("Total error = bias^2 + variance + noise; degree chunna matlab")
    print("bias aur variance ke darmiyan tawazun chunna hai.")
