"""Day 03 — Overfitting.

Overfitting matlab model asal pattern seekhne ke bajaye train data ke
noise (random upar-neeche) ko bhi yaad kar le. Train score zabardast
lagta hai, lekin naya data aate hi score gir jata hai — bilkul us
student ki tarah jo past paper ke jawab ratta kar le, sawal badalte hi
fail.

Is experiment mein asal relation seedha hai: y = 2x + 1, us par thoda
noise hai. Hum polynomial regression mukhtalif degrees par fit karte
hain:

- Degree 1 (seedhi line): asal pattern pakadta hai.
- Degree 7 (bohat zyada flexible): har train point ke peeche bhaagta
  hai, noise ko bhi "seekh" leta hai.

Natija: degree barhne se train error girta rehta hai, lekin test error
ek had ke baad barhne lagta hai. Yahi gap overfitting ki pehchan hai —
is liye Day 02 wala test set lazmi hai: train score akela jhoot bol
sakta hai.
"""

from __future__ import annotations

import random


def true_function(x: float) -> float:
    """Asal pattern jo model ko seekhna chahiye."""
    return 2 * x + 1


def make_data(n: int, seed: int, noise: float = 0.3) -> tuple[list, list]:
    """x in [0, 1], y = asal pattern + random noise."""
    rng = random.Random(seed)
    xs = [rng.random() for _ in range(n)]
    ys = [true_function(x) + rng.gauss(0, noise) for x in xs]
    return xs, ys


def _solve(matrix: list, vector: list) -> list:
    """Gaussian elimination with partial pivoting (chhota sa solver)."""
    n = len(vector)
    rows = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix: degree data ke liye zyada hai.")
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


def fit_polynomial(xs: list, ys: list, degree: int) -> list:
    """Least-squares polynomial fit; coefficients low-to-high order mein."""
    if degree < 0:
        raise ValueError("degree negative nahi ho sakta.")
    if len(xs) != len(ys) or len(xs) <= degree:
        raise ValueError("Fit ke liye degree se zyada points chahiye.")
    size = degree + 1
    # Normal equations: (A^T A) c = A^T y, jahan A ki har row [1, x, x^2, ...]
    matrix = [
        [sum(x ** (i + j) for x in xs) for j in range(size)]
        for i in range(size)
    ]
    vector = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(size)]
    return _solve(matrix, vector)


def predict(coefficients: list, x: float) -> float:
    return sum(c * x ** i for i, c in enumerate(coefficients))


def mse(coefficients: list, xs: list, ys: list) -> float:
    """Mean squared error: prediction aur asal y ka average squared farq."""
    return sum((predict(coefficients, x) - y) ** 2 for x, y in zip(xs, ys)) / len(xs)


def compare_degrees(degrees=(1, 2, 3, 5, 7), seed: int = 42) -> list:
    """Har degree ke liye (degree, train_mse, test_mse) wapas karo."""
    train_x, train_y = make_data(15, seed=seed)
    test_x, test_y = make_data(200, seed=seed + 1)  # naya, unseen data
    results = []
    for degree in degrees:
        coeffs = fit_polynomial(train_x, train_y, degree)
        results.append(
            (degree, mse(coeffs, train_x, train_y), mse(coeffs, test_x, test_y))
        )
    return results


if __name__ == "__main__":
    print("Asal pattern: y = 2x + 1 (+ noise). Train points: 15\n")
    print(f"{'Degree':<8}{'Train MSE':<14}{'Test MSE':<14}")
    for degree, train_mse, test_mse in compare_degrees():
        print(f"{degree:<8}{train_mse:<14.4f}{test_mse:<14.4f}")
    print(
        "\nNote: degree barhne se train MSE girta raha, lekin test MSE "
        "barh gaya.\nModel ne pattern nahi, noise yaad kar liya — yahi "
        "overfitting hai."
    )
