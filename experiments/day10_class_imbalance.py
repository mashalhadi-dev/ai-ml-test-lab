"""Day 10 — Class imbalance (ek class boht zyada, doosri boht kam).

Fraud detection, bemaari ki pehchan, spam — asal maslon mein aksar
ek class boht aam hoti hai aur doosri boht nadir. Maslan 100
transactions mein 95 asal (0) aur sirf 5 fraud (1).

Yahan sab se bada dhoka accuracy hai: jo model hamesha "fraud
nahi" kahe, us ki accuracy 95% hai — lekin woh ek bhi fraud nahi
pakarta. Day 04 mein precision/recall se ye dekha tha; aaj is
maslay ke hal dekhte hain:

1. Balanced accuracy — har class ki recall ka average. Hamesha-
   majority model ko ye 50% deti hai (coin toss jitna), 95% nahi.
2. Class weights — training mein nadir class ki ghalti ko zyada
   wazan do: weight = total / (classes * us class ki tadaad).
   Fraud ki ghalti yahan asal transaction se 19 guna mehngi hai.
3. Oversampling — minority class ki copies bana kar barabar karo.
   Data zaya nahi hota, lekin copies nayi maloomat nahi laatin;
   model unhi 5 fraud ko rat sakta hai (overfitting, Day 03).
4. Undersampling — majority class kam kar do. Saaf hal hai, lekin
   95 mein se 90 asal rows phenk diye — data zaya.

Ek zaroori usool: resampling sirf TRAIN data par karo. Test data
asal duniya jaisa hi rakho (95/5), warna evaluation jhoot bolegi —
ye bhi Day 01 wali leakage hi hai, bas doosri shakal mein.
"""

from __future__ import annotations

import random
from collections import Counter


def class_counts(labels: list) -> dict:
    """Har class kitni dafa aayi."""
    if not labels:
        raise ValueError("Khali labels ki class counts nahi hoti.")
    return dict(Counter(labels))


def majority_label(labels: list):
    """Sab se aam class — woh label jo sust model hamesha kahega."""
    counts = class_counts(labels)
    return max(counts, key=counts.get)


def accuracy(y_true: list, y_pred: list) -> float:
    """Sahi predictions ka hissa. Imbalanced data par ye dhoka hai."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true aur y_pred barabar aur ghair-khali hon.")
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    return correct / len(y_true)


def recall_per_class(y_true: list, y_pred: list) -> dict:
    """Har class ki recall: us class ke kitne asal cases pakray."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true aur y_pred barabar aur ghair-khali hon.")
    recalls = {}
    for label in sorted(set(y_true), key=str):
        total = sum(1 for true in y_true if true == label)
        caught = sum(
            1 for true, pred in zip(y_true, y_pred)
            if true == label and pred == label
        )
        recalls[label] = caught / total
    return recalls


def balanced_accuracy(y_true: list, y_pred: list) -> float:
    """Har class ki recall ka average — majority class isay nahi khareed sakti."""
    recalls = recall_per_class(y_true, y_pred)
    return sum(recalls.values()) / len(recalls)


def class_weights(labels: list) -> dict:
    """Inverse-frequency weights: nadir class ki ghalti mehngi.

    weight = total / (classes ki tadaad * us class ki tadaad).
    Balanced data par har weight 1.0 hota hai.
    """
    counts = class_counts(labels)
    total = len(labels)
    return {
        label: total / (len(counts) * count)
        for label, count in counts.items()
    }


def oversample(rows: list, labels: list, seed: int = 42) -> tuple[list, list]:
    """Minority class ki copies bana kar har class majority jitni karo.

    Copies seed ke saath chuni jati hain taake result dobara wahi
    aaye. Yaad rahe: copy nayi maloomat nahi hai, sirf wazan hai.
    """
    if len(rows) != len(labels) or not labels:
        raise ValueError("rows aur labels barabar aur ghair-khali hon.")
    counts = class_counts(labels)
    target = max(counts.values())
    rng = random.Random(seed)
    new_rows, new_labels = list(rows), list(labels)
    for label, count in counts.items():
        members = [row for row, lab in zip(rows, labels) if lab == label]
        for _ in range(target - count):
            new_rows.append(rng.choice(members))
            new_labels.append(label)
    return new_rows, new_labels


def undersample(rows: list, labels: list, seed: int = 42) -> tuple[list, list]:
    """Har class ko minority jitna kar do — majority rows phenk kar.

    Saaf lekin mehnga: phenki hui rows wapas nahi aatin.
    """
    if len(rows) != len(labels) or not labels:
        raise ValueError("rows aur labels barabar aur ghair-khali hon.")
    counts = class_counts(labels)
    target = min(counts.values())
    rng = random.Random(seed)
    new_rows, new_labels = [], []
    for label in counts:
        members = [row for row, lab in zip(rows, labels) if lab == label]
        chosen = rng.sample(members, target)
        new_rows.extend(chosen)
        new_labels.extend([label] * target)
    return new_rows, new_labels


if __name__ == "__main__":
    # 100 transactions: 95 asal (0), 5 fraud (1).
    y_true = [0] * 95 + [1] * 5
    print(f"Class counts: {class_counts(y_true)}")

    # Sust model: hamesha "fraud nahi".
    lazy_pred = [majority_label(y_true)] * len(y_true)
    print(f"\nHamesha-majority model:")
    print(f"  accuracy          = {accuracy(y_true, lazy_pred):.0%}")
    print(f"  recall per class  = {recall_per_class(y_true, lazy_pred)}")
    print(f"  balanced accuracy = {balanced_accuracy(y_true, lazy_pred):.0%}")
    print("  95% accuracy, lekin fraud ek bhi nahi pakra.")

    # Behtar model: 5 mein se 4 fraud pakray, 5 asal par jhoota alarm.
    better_pred = [1] * 5 + [0] * 90 + [1] * 4 + [0]
    print(f"\nFraud pakarne wala model (4/5 fraud, 5 jhoote alarm):")
    print(f"  accuracy          = {accuracy(y_true, better_pred):.0%}")
    print(f"  recall per class  = "
          f"{{0: {recall_per_class(y_true, better_pred)[0]:.3f}, "
          f"1: {recall_per_class(y_true, better_pred)[1]:.3f}}}")
    print(f"  balanced accuracy = "
          f"{balanced_accuracy(y_true, better_pred):.1%}")
    print("  Accuracy kam, lekin asal kaam zyada — metric sahi chuno.")

    weights = class_weights(y_true)
    print(f"\nClass weights: {{0: {weights[0]:.3f}, 1: {weights[1]:.1f}}}")
    print(f"  Fraud ki ek ghalti asal ki ghalti se "
          f"{weights[1] / weights[0]:.0f} guna mehngi.")

    rows = list(range(100))
    over_rows, over_labels = oversample(rows, y_true)
    under_rows, under_labels = undersample(rows, y_true)
    print(f"\nOversampling:  {len(y_true)} -> {len(over_labels)} rows, "
          f"counts {class_counts(over_labels)} (copies, nayi maloomat nahi)")
    print(f"Undersampling: {len(y_true)} -> {len(under_labels)} rows, "
          f"counts {class_counts(under_labels)} (90 asal rows zaya)")

    print(
        "\nImbalanced data par accuracy dhoka hai; balanced accuracy "
        "aur\nper-class recall dekho, class weights ya resampling "
        "sirf train par karo."
    )
