"""Day 07 — Feature Scaling (standardization).

Masla: features ki units alag hoti hain. Age 22-60 saal, income
40,000-65,000 rupay. Distance-based model (kNN, centroid, SVM,
gradient descent) mein income ka farq hazaaron mein hota hai aur
age ka farq chand saal — to faisla sirf income karta hai, age
jaise maujood hi nahi. Model ghalat nahi, scale ghalat hai.

Hal: standardization (z-score) — har feature se us ka mean ghatao,
std se taqseem karo. Har feature ka mean 0 aur std 1 ho jata hai,
phir dono barabar wazan se bolte hain.

Day 01 wali baat yahan bhi: mean/std sirf TRAIN data se nikalo,
phir wahi numbers test/query par lagao — warna leakage.
"""

from __future__ import annotations

import math
import statistics


def fit_scaler(X: list) -> tuple:
    """Har column ka (mean, std) sirf diye gaye (train) data se nikalo."""
    if not X:
        raise ValueError("Khali data par scaler fit nahi ho sakta.")
    columns = list(zip(*X))
    means = [statistics.mean(col) for col in columns]
    # pstdev: yehi train set hamari poori kahani hai.
    # Constant feature ka std 0 hota hai — 1 rakh do taake taqseem
    # phate nahi; woh feature waise bhi koi farq nahi batata.
    stds = [statistics.pstdev(col) or 1.0 for col in columns]
    return means, stds


def transform(X: list, means: list, stds: list) -> list:
    """Fit kiye hue mean/std se har value ko z-score mein badlo."""
    return [
        [(value - mean) / std for value, mean, std in zip(row, means, stds)]
        for row in X
    ]


def euclidean(a: list, b: list) -> float:
    """Do points ke darmiyan seedhi line ka faasla."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def nearest_neighbor(X: list, y: list, query: list):
    """Sab se qareeb train point ki class wapas karo (1-NN)."""
    if len(X) != len(y) or not X:
        raise ValueError("X aur y barabar aur ghair-khali honay chahiye.")
    nearest = min(range(len(X)), key=lambda i: euclidean(X[i], query))
    return y[nearest], nearest


if __name__ == "__main__":
    # Features: [age (saal), income (rupay)]. Class 0 = young group,
    # class 1 = senior group. Dono ki income milti-julti hai, asal
    # farq age ka hai — lekin scale income ke haq mein hai.
    X = [
        [22, 40000], [25, 50000], [28, 45000], [30, 60000],
        [52, 52000], [55, 51000], [58, 65000], [60, 58000],
    ]
    y = [0, 0, 0, 0, 1, 1, 1, 1]

    # Query: 26 saal, income 50,900 — saaf young group (class 0).
    query = [26, 50900]

    pred, idx = nearest_neighbor(X, y, query)
    print(f"Bina scaling: query {query} -> class {pred} "
          f"(sab se qareeb train point {X[idx]})")
    print("  Income mein sirf 100 rupay ka farq age ke 29 saal par "
          "bhari par gaya — ghalat jawab.")

    # Scaler sirf train par fit, phir query par wahi lagao.
    means, stds = fit_scaler(X)
    X_scaled = transform(X, means, stds)
    query_scaled = transform([query], means, stds)[0]
    pred, idx = nearest_neighbor(X_scaled, y, query_scaled)
    print(f"\nScaling ke baad: query -> class {pred} "
          f"(sab se qareeb train point {X[idx]})")
    print(f"  Train means: age {means[0]:.2f}, income {means[1]:,.0f}")
    print(f"  Train stds:  age {stds[0]:.2f}, income {stds[1]:,.0f}")
    print(
        "\nWahi data, wahi model — sirf scale theek kiya aur jawab "
        "theek ho gaya. Distance wala model pehle scale mangta hai."
    )
