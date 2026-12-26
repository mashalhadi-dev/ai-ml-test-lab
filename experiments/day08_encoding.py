"""Day 08 — Encoding (categorical features ko numbers mein badalna).

Masla: model sirf numbers samajhta hai, lekin sheher, rang, size
jaise features words hote hain. Sab se asan hal label encoding hai:
Talagang=0, Lahore=1, Karachi=2. Lekin is se model ko ek jhooti
tartib (order) mil jati hai — jaise Karachi, Lahore se "bara" hai,
aur Karachi-Talagang ka faasla Lahore-Talagang se dugna hai.
Shehron mein aisi koi tartib hoti hi nahi; ye numbers jhoot bolte
hain, aur distance/linear model us jhoot par faisla karta hai.

Hal: one-hot encoding — har category ka apna column, jo category
hai wahan 1, baaki sab 0. Kisi ko kisi se bara ya qareeb nahi
kaha jata; har jora barabar faasle par hai.

Lekin jahan tartib asal ho (size: S < M < L), wahan ordinal
encoding sahi hai — wahan order jhoot nahi, haqeeqat hai.

Day 01 wali baat yahan bhi: categories sirf TRAIN data se seekho.
Test mein nayi category aaye to naya column mat banao (shape badal
jayegi) — all-zero row do, model sambhal lega.
"""

from __future__ import annotations

import math


def fit_categories(values: list) -> list:
    """Train data se categories seekho, sorted taake har run mein
    wahi tartib mile (set ki tartib par bharosa nahi kar sakte)."""
    if not values:
        raise ValueError("Khali data se categories nahi seekh sakte.")
    return sorted(set(values))


def label_encode(values: list, categories: list) -> list:
    """Har category ko us ka index de do: 0, 1, 2, ...

    Yehi woh encoding hai jo nominal data par jhooti tartib aur
    jhoota faasla bana deti hai — experiment mein dikhaya hai.
    """
    index = {category: i for i, category in enumerate(categories)}
    encoded = []
    for value in values:
        if value not in index:
            raise ValueError(f"Unknown category: {value!r}")
        encoded.append(index[value])
    return encoded


def one_hot_encode(values: list, categories: list) -> list:
    """Har value ko ek vector banao: apni category par 1, baaki 0.

    Train mein na dekhi hui (unseen) category par all-zero row
    milti hai — crash nahi, naya column bhi nahi. Shape hamesha
    len(categories) rehti hai, jo model ko chahiye.
    """
    index = {category: i for i, category in enumerate(categories)}
    rows = []
    for value in values:
        row = [0] * len(categories)
        if value in index:
            row[index[value]] = 1
        # unseen category: row all-zero rehti hai, jaan boojh kar
        rows.append(row)
    return rows


def ordinal_encode(values: list, ordered_categories: list) -> list:
    """Jahan tartib asal ho (S < M < L) wahan order wala number do.

    Label encoding se farq sirf itna hai ke yahan tartib tum khud
    dete ho aur woh haqeeqat hai, alphabet ki majboori nahi.
    """
    return label_encode(values, ordered_categories)


def euclidean(a: list, b: list) -> float:
    """Do points ke darmiyan seedhi line ka faasla (Day 07 se)."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


if __name__ == "__main__":
    # Nominal feature: sheher. In mein koi chhota-bara nahi hota.
    train_cities = ["Lahore", "Karachi", "Talagang", "Lahore", "Karachi"]
    categories = fit_categories(train_cities)
    print(f"Train se seekhi categories: {categories}")

    labels = {city: label_encode([city], categories)[0] for city in categories}
    print(f"\nLabel encoding: {labels}")
    print(
        f"  Faasla Karachi-Talagang = "
        f"{abs(labels['Karachi'] - labels['Talagang'])}, "
        f"Lahore-Talagang = {abs(labels['Lahore'] - labels['Talagang'])}"
    )
    print("  Model samjhega Karachi, Talagang se dugna door hai —")
    print("  halanke shehron mein aisa koi faasla hota hi nahi. Jhoot.")

    one_hot = {city: one_hot_encode([city], categories)[0]
               for city in categories}
    print(f"\nOne-hot encoding: {one_hot}")
    pairs = [("Karachi", "Talagang"), ("Lahore", "Talagang"),
             ("Karachi", "Lahore")]
    for first, second in pairs:
        print(f"  Faasla {first}-{second} = "
              f"{euclidean(one_hot[first], one_hot[second]):.3f}")
    print("  Har jora barabar faasle par — koi jhooti tartib nahi.")

    # Test mein naya sheher: crash nahi, all-zero row.
    unseen = one_hot_encode(["Islamabad"], categories)[0]
    print(f"\nUnseen category 'Islamabad' -> {unseen} "
          "(all-zero, shape wahi)")

    # Jahan tartib asal hai, wahan ordinal encoding sahi hai.
    sizes = ordinal_encode(["S", "L", "M"], ["S", "M", "L"])
    print(f"\nSizes S, L, M ordinal encoding se: {sizes} "
          "(S < M < L asal tartib hai, is liye ye number sach hai)")

    print(
        "\nNominal data par label encoding model ko jhooti tartib "
        "sikha deti hai;\none-hot har category ko barabar khara "
        "karta hai. Tartib asal ho to ordinal, warna one-hot."
    )
