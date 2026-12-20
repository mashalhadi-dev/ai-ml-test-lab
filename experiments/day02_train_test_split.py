"""Day 02 — Train/Test Split.

Model ko train aur test dono ek hi data par karna aise hai jaise exam se
pehle wahi sawal ratta kar lena: score acha lagega, lekin asal samajh
measure nahi hogi. Is liye data ko pehle do hisson mein baant-te hain:

- Train set: model is par seekhta hai.
- Test set: model ne ye kabhi nahi dekha; final score isi par banta hai.

Do ahem baatein:
1. Shuffle lazmi hai. Agar data order mein ho (masalan pehle saari
   class A, phir class B) aur hum baghair shuffle split kar dein, to
   test set mein sirf ek class reh sakti hai aur score bekaar ho jata hai.
2. Seed fix karne se split reproducible hota hai — har run mein wahi
   train/test milega, taake results compare ho saken.

Classification mein stratified split behtar hota hai: har class ka
proportion train aur test dono mein takreeban waisa hi rehta hai jaisa
poori data mein tha.
"""

from __future__ import annotations

import random
from collections import defaultdict


def train_test_split(
    data: list, test_ratio: float = 0.2, seed: int = 42
) -> tuple[list, list]:
    """Shuffle with a fixed seed, then split into (train, test)."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1 (exclusive).")
    if len(data) < 2:
        raise ValueError("Need at least 2 rows to split.")

    shuffled = list(data)  # asal list ko change nahi karna
    random.Random(seed).shuffle(shuffled)

    test_size = max(1, round(len(shuffled) * test_ratio))
    test = shuffled[:test_size]
    train = shuffled[test_size:]
    if not train:
        raise ValueError("test_ratio too large: train set would be empty.")
    return train, test


def stratified_split(
    data: list, labels: list, test_ratio: float = 0.2, seed: int = 42
) -> tuple[list, list, list, list]:
    """Split so each class keeps ~the same proportion in train and test.

    Returns (train_data, test_data, train_labels, test_labels).
    """
    if len(data) != len(labels):
        raise ValueError("data and labels must have the same length.")

    indices_by_label: dict = defaultdict(list)
    for index, label in enumerate(labels):
        indices_by_label[label].append(index)

    rng = random.Random(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in sorted(indices_by_label, key=str):
        indices = list(indices_by_label[label])
        rng.shuffle(indices)
        # Har class se kam az kam 1 row test mein, lekin train bhi khaali na ho.
        test_size = min(len(indices) - 1, max(1, round(len(indices) * test_ratio)))
        if test_size < 1:
            raise ValueError(f"Class {label!r} has too few rows to split.")
        test_idx.extend(indices[:test_size])
        train_idx.extend(indices[test_size:])

    pick = lambda items, idxs: [items[i] for i in idxs]
    return (
        pick(data, train_idx),
        pick(data, test_idx),
        pick(labels, train_idx),
        pick(labels, test_idx),
    )


if __name__ == "__main__":
    # Ordered data: pehle 80 "pass", phir 20 "fail" — shuffle na ho to
    # test set mein sirf "fail" aayenge.
    labels = ["pass"] * 80 + ["fail"] * 20
    data = list(range(100))

    train, test = train_test_split(data, test_ratio=0.2, seed=42)
    print(f"Simple split:  train={len(train)}  test={len(test)}")
    print(f"  test labels: pass={sum(labels[i] == 'pass' for i in test)}"
          f"  fail={sum(labels[i] == 'fail' for i in test)}")

    _, _, train_labels, test_labels = stratified_split(
        data, labels, test_ratio=0.2, seed=42
    )
    print(f"Stratified:    train={len(train_labels)}  test={len(test_labels)}")
    print(f"  test labels: pass={test_labels.count('pass')}"
          f"  fail={test_labels.count('fail')}  (asal ratio 80/20 tha)")

    print(
        "\nNote: stratified split ne test mein bhi 80/20 ka ratio rakha. "
        "Baghair is ke, chhoti class test se ghayab bhi ho sakti hai."
    )
