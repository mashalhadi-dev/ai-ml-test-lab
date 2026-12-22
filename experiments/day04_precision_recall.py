"""Day 04 — Precision aur Recall.

Accuracy akeli jhoot bol sakti hai. Agar 100 emails mein sirf 5 spam
hain aur model har email ko "spam nahi" keh de, to accuracy 95% hai —
lekin model ne ek bhi spam nahi pakda. Kaam zero, score zabardast.

Is liye classification mein do alag sawal poochte hain:

- Precision: model ne jin ko "positive" kaha, un mein se kitne asal
  mein positive thay? (Galat alarm kitne hue?)
- Recall: asal positives mein se model ne kitne pakad liye?
  (Kitne positive choot gaye?)

Dono ke darmiyan trade-off hai: threshold sakht karo to precision
barhti hai lekin recall girti hai; threshold naram karo to ulta hota
hai. Sahi balance maslay par depend karta hai — spam filter mein
galat alarm (precision) mehnga hai, bemari ki screening mein choota
hua mareez (recall) mehnga hai.

F1 dono ka harmonic mean hai: ek number mein summary, lekin dono ko
alag dekhna phir bhi zaroori hai.
"""

from __future__ import annotations


def confusion_counts(y_true: list, y_pred: list) -> dict:
    """TP, FP, TN, FN gin kar do. Labels 0/1 honay chahiye."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true aur y_pred ki length barabar honi chahiye.")
    if not y_true:
        raise ValueError("Khali list par metrics nahi bante.")
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for true, pred in zip(y_true, y_pred):
        if true not in (0, 1) or pred not in (0, 1):
            raise ValueError("Labels sirf 0 ya 1 honay chahiye.")
        if true == 1 and pred == 1:
            counts["tp"] += 1
        elif true == 0 and pred == 1:
            counts["fp"] += 1
        elif true == 0 and pred == 0:
            counts["tn"] += 1
        else:
            counts["fn"] += 1
    return counts


def precision(counts: dict) -> float:
    """Positive kaha, kitna sahi tha? TP / (TP + FP)."""
    predicted_positive = counts["tp"] + counts["fp"]
    if predicted_positive == 0:
        # Model ne kuch positive kaha hi nahi: precision define nahi
        # hoti, is liye 0.0 wapas karte hain taake galat fehmi na ho.
        return 0.0
    return counts["tp"] / predicted_positive


def recall(counts: dict) -> float:
    """Asal positives mein se kitne pakde? TP / (TP + FN)."""
    actual_positive = counts["tp"] + counts["fn"]
    if actual_positive == 0:
        return 0.0
    return counts["tp"] / actual_positive


def f1_score(counts: dict) -> float:
    """Precision aur recall ka harmonic mean."""
    p, r = precision(counts), recall(counts)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def accuracy(counts: dict) -> float:
    """(TP + TN) / total — imbalanced data par dhoka de sakti hai."""
    total = counts["tp"] + counts["fp"] + counts["tn"] + counts["fn"]
    return (counts["tp"] + counts["tn"]) / total


def metrics(y_true: list, y_pred: list) -> dict:
    """Ek hi call mein saaray metrics."""
    counts = confusion_counts(y_true, y_pred)
    return {
        **counts,
        "precision": precision(counts),
        "recall": recall(counts),
        "f1": f1_score(counts),
        "accuracy": accuracy(counts),
    }


def predict_with_threshold(scores: list, threshold: float) -> list:
    """Score threshold se upar ho to positive (1), warna 0."""
    return [1 if score >= threshold else 0 for score in scores]


def threshold_sweep(y_true: list, scores: list, thresholds) -> list:
    """Har threshold par (threshold, precision, recall) wapas karo.

    Threshold barhne se model kam positive kehta hai: aam tor par
    precision barhti hai, recall girti hai — yahi trade-off hai.
    """
    if len(y_true) != len(scores):
        raise ValueError("y_true aur scores ki length barabar honi chahiye.")
    results = []
    for threshold in thresholds:
        counts = confusion_counts(y_true, predict_with_threshold(scores, threshold))
        results.append((threshold, precision(counts), recall(counts)))
    return results


if __name__ == "__main__":
    # 100 emails: 5 spam (1), 95 normal (0). Model sab ko normal kehta hai.
    y_true = [1] * 5 + [0] * 95
    lazy_model = [0] * 100
    m = metrics(y_true, lazy_model)
    print("Lazy model (har email = 'spam nahi'):")
    print(f"  Accuracy:  {m['accuracy']:.0%}  <- zabardast lagti hai")
    print(f"  Precision: {m['precision']:.2f}")
    print(f"  Recall:    {m['recall']:.2f}  <- ek bhi spam nahi pakda")
    print(f"  F1:        {m['f1']:.2f}\n")

    # Ab ek asal model: har email ka spam score, threshold badal kar dekho.
    scores = [0.95, 0.9, 0.8, 0.6, 0.4] + [0.7, 0.55, 0.3] + [0.1] * 92
    print("Threshold sweep (wahi data, mukhtalif sakhti):")
    print(f"{'Threshold':<12}{'Precision':<12}{'Recall':<12}")
    for threshold, p, r in threshold_sweep(y_true, scores, (0.3, 0.5, 0.75, 0.92)):
        print(f"{threshold:<12}{p:<12.2f}{r:<12.2f}")
    print(
        "\nNote: threshold sakht kiya to precision barhi, recall giri.\n"
        "Koi ek 'best' threshold nahi — galat alarm mehnga hai ya\n"
        "choota hua positive, ye masla decide karta hai."
    )
