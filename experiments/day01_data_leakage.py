"""Day 01 — Data Leakage.

Data leakage tab hota hai jab model ko woh information mil jaye jo asal
prediction ke waqt available nahi hogi. Ek aam ghalti: scaler (mean/std)
ko poori dataset par fit karna, test data samait. Is se test data ki
information training mein leak ho jati hai aur score asal se behtar lagta hai.

Sahi tareeqa: pehle train/test split, phir scaler sirf train par fit,
aur wahi scaler test par apply.
"""

from __future__ import annotations

import statistics


def fit_scaler(values: list[float]) -> tuple[float, float]:
    """Return (mean, std) of the given values."""
    mean = statistics.fmean(values)
    std = statistics.pstdev(values)
    if std == 0:
        raise ValueError("Cannot scale constant values (std = 0).")
    return mean, std


def transform(values: list[float], mean: float, std: float) -> list[float]:
    return [(value - mean) / std for value in values]


def scale_correctly(
    train: list[float], test: list[float]
) -> tuple[list[float], list[float]]:
    """Fit the scaler on train only, then transform both splits."""
    mean, std = fit_scaler(train)
    return transform(train, mean, std), transform(test, mean, std)


def scale_with_leakage(
    train: list[float], test: list[float]
) -> tuple[list[float], list[float]]:
    """Wrong way, kept for comparison: fit on train + test combined."""
    mean, std = fit_scaler(train + test)
    return transform(train, mean, std), transform(test, mean, std)


if __name__ == "__main__":
    train = [10.0, 12.0, 14.0, 16.0]
    test = [100.0, 110.0]  # test data train se bohat mukhtalif hai

    correct_train, correct_test = scale_correctly(train, test)
    leaky_train, leaky_test = scale_with_leakage(train, test)

    print("Correct (fit on train only):")
    print("  train:", [round(v, 3) for v in correct_train])
    print("  test: ", [round(v, 3) for v in correct_test])
    print("Leaky (fit on train + test):")
    print("  train:", [round(v, 3) for v in leaky_train])
    print("  test: ", [round(v, 3) for v in leaky_test])
    print(
        "\nNote: leaky tareeqay mein test values chhoti lagti hain, kyunke "
        "scaler ne test data pehle hi dekh liya tha. Yahi leakage hai."
    )
