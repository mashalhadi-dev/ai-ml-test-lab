"""Day 15 — Data Validation (kharab data model tak pohanchne se pehle roko).

Pipeline (Day 14) tab hi sahi chalti hai jab data us shakal mein
aaye jis ki model ko umeed hai. Asal duniya ka data aisa nahi hota:
CSV se number bhi string ban kar aata hai, age -5 ya 200 likhi hoti
hai, sheher ke naam mein typo hota hai, aur ek hi id do dafa aa
jati hai. Agar ye rows seedha train mein chali jayen to model ghalat
cheez seekhta hai — aur error bhi nahi aata, is liye pata bhi nahi
chalta. Chup chaap ghalat jawab sab se khatarnak hota hai.

Data validation har row ko pehle se tay shuda qawaneen (schema) par
parkhti hai:

- Har lazmi field maujood ho (id, age, income, city).
- Type sahi ho: age/income number hon, string "60k" na hon.
  Python mein True bhi int ki ek qisam hai, is liye bool alag se
  roka jata hai — age=True ka matlab age 1 nahi hota.
- Range sahi ho: age 0-120 ke andar, income negative na ho, aur
  NaN/infinity bhi number nahi maane jate.
- City sirf allowed list se ho, taake "Lahor" jaisi typo ek nayi
  category na ban jaye (Day 08 encoding ka masla).
- Id duplicate na ho, warna ek hi banda do dafa gin liya jata hai.

Jo row pass ho woh clean hai. Jo fail ho woh phenki nahi jati —
quarantine mein wajah ke saath rakhi jati hai, taake baad mein
dekha ja sake ke data kahan se bigra. Model sirf clean rows par
seekhta hai.

Is experiment mein 10 rows aati hain: 4 saaf, 6 kharab — har kharab
row ek alag wajah se rukti hai.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

ALLOWED_CITIES = {"Lahore", "Karachi", "Islamabad"}
REQUIRED_FIELDS = ("id", "age", "income", "city")

# 4 saaf rows, phir 6 kharab — har ek alag wajah se.
ROWS: list[dict] = [
    {"id": 1, "age": 25, "income": 50000, "city": "Lahore"},
    {"id": 2, "age": 30, "income": 60000, "city": "Karachi"},
    {"id": 3, "age": 35, "income": 70000, "city": "Lahore"},
    {"id": 4, "age": 40, "income": 80000, "city": "Islamabad"},
    {"id": 5, "age": -5, "income": 50000, "city": "Lahore"},
    {"id": 6, "age": 28, "income": -1000, "city": "Karachi"},
    {"id": 7, "age": "thirty", "income": 55000, "city": "Lahore"},
    {"id": 8, "age": 33, "income": "60k", "city": "Karachi"},
    {"id": 9, "age": 29, "income": 65000, "city": "Lahor"},
    {"id": 2, "age": 31, "income": 62000, "city": "Karachi"},
]


@dataclass
class ValidationReport:
    """Clean rows alag, kharab rows wajah ke saath alag."""

    clean: list[dict] = field(default_factory=list)
    quarantined: list[tuple[dict, list[str]]] = field(default_factory=list)


def _is_number(value: object) -> bool:
    # bool int ki subclass hai — True/False ko number mat samjho.
    # NaN aur infinity bhi asal measurement nahi hain.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_rows(rows: list[dict]) -> ValidationReport:
    """Har row ko schema par parkho; fail wali wajah ke saath roko."""
    report = ValidationReport()
    seen_ids: set = set()

    for row in rows:
        reasons: list[str] = []

        for name in REQUIRED_FIELDS:
            if name not in row:
                reasons.append(f"missing:{name}")
        if reasons:
            report.quarantined.append((row, reasons))
            continue

        # Id: positive number ho aur pehle na aaya ho.
        if not _is_number(row["id"]) or row["id"] <= 0:
            reasons.append("id_not_positive")
        elif row["id"] in seen_ids:
            reasons.append("duplicate_id")

        # Age: number ho aur insani range ke andar ho.
        if not _is_number(row["age"]):
            reasons.append("age_not_a_number")
        elif not 0 <= row["age"] <= 120:
            reasons.append("age_out_of_range")

        # Income: number ho aur negative na ho.
        if not _is_number(row["income"]):
            reasons.append("income_not_a_number")
        elif row["income"] < 0:
            reasons.append("income_negative")

        # City: sirf allowed list se — typo nayi category nahi banti.
        if row["city"] not in ALLOWED_CITIES:
            reasons.append("city_not_allowed")

        if reasons:
            report.quarantined.append((row, reasons))
        else:
            # Id sirf tab "dekha hua" gina jata hai jab row clean ho,
            # taake kharab row sahi row ka id na rok le.
            seen_ids.add(row["id"])
            report.clean.append(row)

    return report


def mean_income(rows: list[dict]) -> float:
    """Clean rows ki average income — model ko yehi tasveer milti hai."""
    if not rows:
        raise ValueError("Khaali rows ki average nahi banti.")
    return statistics.fmean(row["income"] for row in rows)


def main() -> None:
    report = validate_rows(ROWS)
    print(f"Kul rows: {len(ROWS)}")
    print(f"Clean: {len(report.clean)} (ids {[r['id'] for r in report.clean]})")
    print(f"Quarantine: {len(report.quarantined)}")
    for row, reasons in report.quarantined:
        print(f"  id={row['id']} roki gayi: {', '.join(reasons)}")
    print(f"Clean rows ki mean income: {mean_income(report.clean):.0f}")
    print(
        "Mean age: "
        f"{statistics.fmean(r['age'] for r in report.clean):.1f} "
        "(age -5 aur 'thirty' wali rows andar nahi gayin)"
    )


if __name__ == "__main__":
    main()
