"""Day 09 — Missing values (data mein khaali jagah).

Asal data mein kuch values hoti hi nahi — user ne age nahi likhi,
sensor band tha, form adhoora reh gaya. Python mein ye None hai,
aur model None par hisaab nahi kar sakta. Teen aam hal hain, aur
do chup chaap data ko bigaad dete hain:

1. Row drop kar do — data kam ho jata hai, aur agar missing hona
   khud ek pattern ho (maslan ameer log income nahi batate) to
   baaki data biased reh jata hai.
2. 0 bhar do — 0 ek asal value hai. Age mein 0 ka matlab newborn;
   average gir jata hai aur model jhoot seekhta hai.
3. Mean/median bhar do (imputation) — sab se aam hal. Mean
   bharne se average wahi rehta hai, lekin variance (phailao)
   sikud jata hai, kyunke bhari hui values bilkul center par
   hoti hain. Median outlier se mehfooz hai: ek 90 saal wala
   mean ko kheench leta hai, median ko nahi.

Day 01 wali baat yahan bhi: fill value sirf TRAIN data se seekho.
Test ka mean use karna leakage hai — aur asal zindagi mein test
row akeli aati hai, us ka apna "mean" hota hi nahi.

Aur agar missing hona khud signal ho, to ek indicator column
(1 = missing tha) add karo, taake model woh pattern bhi seekh sake.
"""

from __future__ import annotations


def known_values(values: list) -> list:
    """None hata kar sirf asal values do."""
    return [value for value in values if value is not None]


def mean(values: list) -> float:
    """Average — khaali list par error, chup chaap 0 nahi."""
    if not values:
        raise ValueError("Khali list ka mean nahi hota.")
    return sum(values) / len(values)


def median(values: list) -> float:
    """Beech wali value — outlier isay kheench nahi sakta."""
    if not values:
        raise ValueError("Khali list ka median nahi hota.")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2


def variance(values: list) -> float:
    """Population variance: values center se kitni phaili hain."""
    center = mean(values)
    return mean([(value - center) ** 2 for value in values])


def fit_fill_value(values: list, strategy: str = "median") -> float:
    """Train data se fill value seekho (None ignore kar ke).

    Strategy "mean" ya "median". Saari values missing hon to
    error — seekhne ko kuch hai hi nahi, andaza mat lagao.
    """
    known = known_values(values)
    if not known:
        raise ValueError("Saari values missing hain, fill value nahi seekh sakte.")
    if strategy == "mean":
        return mean(known)
    if strategy == "median":
        return median(known)
    raise ValueError(f"Unknown strategy: {strategy!r}")


def impute(values: list, fill_value: float) -> list:
    """Har None ki jagah seekhi hui fill value rakho."""
    return [fill_value if value is None else value for value in values]


def missing_indicator(values: list) -> list:
    """1 jahan value missing thi, 0 jahan asal thi.

    Jab missing hona khud ek signal ho (income na batana bhi ek
    maloomat hai), ye column model ko woh pattern deta hai jo
    imputation mita deti hai.
    """
    return [1 if value is None else 0 for value in values]


if __name__ == "__main__":
    # Train ages: do logon ne age nahi likhi, ek 90 saal ke buzurg hain.
    train_ages = [22, 24, None, 26, 28, None, 90]
    known = known_values(train_ages)
    print(f"Train ages: {train_ages}")
    print(f"Asal values ka mean = {mean(known):.2f}, "
          f"median = {median(known):.2f}")
    print("  90 wale buzurg ne mean ko 38 tak kheench liya;")
    print("  median 26 hai — typical age ke qareeb.")

    zero_filled = impute(train_ages, 0)
    print(f"\n0 bharne se mean = {mean(zero_filled):.2f} "
          f"(asal {mean(known):.2f} se gir gaya)")
    print("  Model samjhega do newborn bhi hain — jhoot.")

    mean_fill = fit_fill_value(train_ages, "mean")
    mean_filled = impute(train_ages, mean_fill)
    print(f"\nMean ({mean_fill:.2f}) bharne se mean = "
          f"{mean(mean_filled):.2f} (wahi raha)")
    print(f"  Lekin variance {variance(known):.1f} se sikud kar "
          f"{variance(mean_filled):.1f} ho gaya —")
    print("  bhari hui values center par hain, phailao kam lagta hai.")

    median_fill = fit_fill_value(train_ages, "median")
    median_filled = impute(train_ages, median_fill)
    print(f"\nMedian ({median_fill:.2f}) bharna: {median_filled}")

    # Test row akeli aati hai — fill value train se hi aayegi.
    test_ages = [60, None, 70]
    print(f"\nTest ages {test_ages} train ke median se bhare: "
          f"{impute(test_ages, median_fill)}")
    print("  Test ka apna mean (65) use karna leakage hota (Day 01).")

    print(f"\nMissing indicator: {missing_indicator(train_ages)} "
          "(1 = age nahi likhi thi)")

    print(
        "\nMissing value ko 0 bharna jhoot hai, drop karna data "
        "zaya hai;\nmean/median train se seekh kar bharo, aur "
        "missing hona signal ho to indicator column bhi do."
    )
