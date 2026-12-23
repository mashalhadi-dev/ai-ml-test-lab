"""Day 05 — Confusion Matrix (multi-class).

Day 04 mein precision/recall binary (0/1) thay. Lekin asal duniya mein
aksar classes 2 se zyada hoti hain: cat, dog, bird. Wahan ek number
(accuracy) ye nahi batata ke model *kahan* galti kar raha hai.

Confusion matrix ek table hai:
- Rows = asal (true) class
- Columns = model ki prediction
- Diagonal = sahi jawab
- Diagonal se bahar = confusion — konsi class kis ke saath mix ho rahi hai

Ye farq ahem hai: agar bird ko aksar dog kaha ja raha hai, to masla
bird vs dog ki features ka hai. Accuracy sirf "73% sahi" kehti hai;
matrix kehti hai "theek kahan karna hai".
"""

from __future__ import annotations


def confusion_matrix(y_true: list, y_pred: list, labels=None):
    """(labels, matrix) wapas karo. matrix[i][j] = asal labels[i] ko
    labels[j] predict kiya gaya, kitni baar."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true aur y_pred ki length barabar honi chahiye.")
    if not y_true:
        raise ValueError("Khali list par matrix nahi banta.")
    if labels is None:
        # Sorted taake har run mein order ek jaisa rahe.
        labels = sorted(set(y_true) | set(y_pred))
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for true, pred in zip(y_true, y_pred):
        if true not in index or pred not in index:
            raise ValueError(f"Label labels mein nahi hai: {true!r} / {pred!r}")
        matrix[index[true]][index[pred]] += 1
    return labels, matrix


def accuracy_from_matrix(matrix: list) -> float:
    """Diagonal (sahi) / total — matrix se seedha accuracy."""
    total = sum(sum(row) for row in matrix)
    if total == 0:
        raise ValueError("Khali matrix par accuracy nahi banti.")
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    return correct / total


def row_normalized(matrix: list) -> list:
    """Har row ko fractions mein badlo: asal class ke kitne % kahan gaye.

    Counts se zyada ye parhna asaan hai — "bird ka 30% dog ban gaya"
    foran samajh aata hai, chahe class sizes mukhtalif hon.
    """
    result = []
    for row in matrix:
        total = sum(row)
        if total == 0:
            result.append([0.0] * len(row))
        else:
            result.append([value / total for value in row])
    return result


def per_class_metrics(labels: list, matrix: list) -> dict:
    """Har class ki precision, recall aur support (asal tadaad).

    Precision: is class ki predictions mein kitni sahi theen (column).
    Recall: is class ke asal samples mein kitne pakde gaye (row).
    """
    metrics = {}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(matrix[row][i] for row in range(len(labels)))
        metrics[label] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "support": support,
        }
    return metrics


def most_confused_pair(labels: list, matrix: list):
    """Sab se bari off-diagonal galti: (asal, predicted, count).

    Koi galti na ho to None — model perfect hai, confusion kahin nahi.
    """
    best = None
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i == j:
                continue
            if best is None or matrix[i][j] > best[2]:
                best = (true_label, pred_label, matrix[i][j])
    if best is None or best[2] == 0:
        return None
    return best


def format_matrix(labels: list, matrix: list) -> str:
    """Matrix ko parhne layak table ki shakal do."""
    width = max(len(str(label)) for label in labels) + 2
    header = "true\\pred".ljust(width) + "".join(
        str(label).rjust(width) for label in labels
    )
    lines = [header]
    for label, row in zip(labels, matrix):
        lines.append(
            str(label).ljust(width)
            + "".join(str(value).rjust(width) for value in row)
        )
    return "\n".join(lines)


if __name__ == "__main__":
    # 30 photos: 10 cat, 10 dog, 10 bird. Predictions is tarah ke
    # bird aksar dog ban raha hai — yahi pattern pakadna hai.
    y_true = ["cat"] * 10 + ["dog"] * 10 + ["bird"] * 10
    y_pred = (
        ["cat"] * 8 + ["dog"] * 2
        + ["cat"] + ["dog"] * 7 + ["bird"] * 2
        + ["dog"] * 3 + ["bird"] * 7
    )
    labels, matrix = confusion_matrix(y_true, y_pred)
    print(format_matrix(labels, matrix))
    print(f"\nAccuracy: {accuracy_from_matrix(matrix):.1%} (22/30 sahi)\n")

    print("Row-normalized (asal class ka kitna % kahan gaya):")
    for label, row in zip(labels, row_normalized(matrix)):
        cells = "  ".join(f"{name}={value:.0%}" for name, value in zip(labels, row))
        print(f"  {label:<6} {cells}")

    print("\nPer-class metrics:")
    for label, m in per_class_metrics(labels, matrix).items():
        print(
            f"  {label:<6} precision={m['precision']:.2f} "
            f"recall={m['recall']:.2f} support={m['support']}"
        )

    true_label, pred_label, count = most_confused_pair(labels, matrix)
    print(
        f"\nSab se bari confusion: asal '{true_label}' ko {count} baar "
        f"'{pred_label}' kaha gaya."
    )
    print(
        "Accuracy ne sirf 73% kaha; matrix ne bata diya ke theek "
        "bird vs dog karna hai."
    )
