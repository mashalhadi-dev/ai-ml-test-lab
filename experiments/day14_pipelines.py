"""Day 14 — Pipelines (saare steps ek band dabbe mein).

Asal model kabhi akela nahi chalta. Pehle missing values bharne
parte hain (Day 09), phir feature scale karna parta hai (Day 07),
tab ja kar model seekhta hai. Agar ye steps alag alag haath se
karo to do ghaltiyan aam hain:

- Scaler/imputer poori data (train + test) par fit kar diya —
  test ki maloomat train mein leak ho gayi (Day 01).
- Train par ek tareeqa, naye data par doosra tareeqa lag gaya —
  model ko woh shakal mili hi nahi jis par woh seekha tha.

Pipeline in steps ko ek tartib mein bandh deti hai:

    raw x -> median imputer -> standard scaler -> linear model

Pipeline sirf train data par fit hoti hai. Har step apne numbers
(median, mean, std) train se seekhta hai aur phir woh numbers
jam (freeze) ho jate hain. Naya data aaye to wohi jame hue
numbers lagte hain — test data kitna bhi ajeeb ho, pipeline ke
seekhe hue numbers nahi badalte. Yehi leakage se bachao hai.

Is experiment mein asal qanoon y = 3x hai. Train x mein ek value
missing hai. Pipeline pehle median (4) bharti hai, phir train ke
mean (4) aur std (sqrt(2)) se scale karti hai, phir model seekhti
hai. Naye x = 8 par jawab 24 aata hai, aur missing x par bhi
jawab milta hai (12) — kyunke imputer pipeline ke andar hai.
"""

from __future__ import annotations

import math
import statistics


# Asal qanoon y = 3x; teesri row ka x missing hai (asal 4 tha).
TRAIN_X: list[float | None] = [2.0, 4.0, None, 6.0]
TRAIN_Y = [6.0, 12.0, 12.0, 18.0]


class MedianImputer:
    """Missing values ko train ke median se bharo (Day 09)."""

    def __init__(self) -> None:
        self.median_: float | None = None

    def fit(self, xs: list[float | None]) -> "MedianImputer":
        present = [x for x in xs if x is not None]
        if not present:
            raise ValueError("Saari values missing hain, median nahi ban sakta.")
        self.median_ = statistics.median(present)
        return self

    def transform(self, xs: list[float | None]) -> list[float]:
        if self.median_ is None:
            raise RuntimeError("Pehle fit karo, phir transform.")
        return [self.median_ if x is None else x for x in xs]

    def fit_transform(self, xs: list[float | None]) -> list[float]:
        return self.fit(xs).transform(xs)


class StandardScaler:
    """x ko (x - mean) / std mein badlo; mean/std train se (Day 07)."""

    def __init__(self) -> None:
        self.mean_: float | None = None
        self.std_: float | None = None

    def fit(self, xs: list[float]) -> "StandardScaler":
        if not xs:
            raise ValueError("Khaali data par scaler fit nahi hota.")
        if any(x is None for x in xs):
            # Tartib ki ahmiyat: pehle imputer, phir scaler.
            raise ValueError("Scaler missing value nahi sambhal sakta — pehle impute karo.")
        self.mean_ = statistics.fmean(xs)
        self.std_ = statistics.pstdev(xs)
        if self.std_ == 0:
            raise ValueError("Saari values ek jaisi hain, std zero hai.")
        return self

    def transform(self, xs: list[float]) -> list[float]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Pehle fit karo, phir transform.")
        return [(x - self.mean_) / self.std_ for x in xs]

    def fit_transform(self, xs: list[float]) -> list[float]:
        return self.fit(xs).transform(xs)


class LinearModel:
    """Scaled x par seedhi line: y = intercept + slope * z."""

    def __init__(self) -> None:
        self.slope_: float | None = None
        self.intercept_: float | None = None

    def fit(self, zs: list[float], ys: list[float]) -> "LinearModel":
        if not zs or len(zs) != len(ys):
            raise ValueError("zs aur ys barabar aur khaali na hon.")
        z_mean = statistics.fmean(zs)
        y_mean = statistics.fmean(ys)
        denominator = sum((z - z_mean) ** 2 for z in zs)
        if denominator == 0:
            raise ValueError("Saare z ek jaisay hain, slope nahi seekha ja sakta.")
        self.slope_ = (
            sum((z - z_mean) * (y - y_mean) for z, y in zip(zs, ys)) / denominator
        )
        self.intercept_ = y_mean - self.slope_ * z_mean
        return self

    def predict(self, zs: list[float]) -> list[float]:
        if self.slope_ is None or self.intercept_ is None:
            raise RuntimeError("Pehle fit karo, phir predict.")
        return [self.intercept_ + self.slope_ * z for z in zs]


class Pipeline:
    """Imputer -> scaler -> model, ek hi dabbe mein band.

    fit sirf train data par hota hai; predict ke waqt har step
    apne jame hue train numbers istemal karta hai.
    """

    def __init__(self) -> None:
        self.imputer = MedianImputer()
        self.scaler = StandardScaler()
        self.model = LinearModel()
        self.fitted_ = False

    def fit(self, xs: list[float | None], ys: list[float]) -> "Pipeline":
        # Tartib lazmi hai: pehle missing bharo, phir scale, phir seekho.
        filled = self.imputer.fit_transform(xs)
        scaled = self.scaler.fit_transform(filled)
        self.model.fit(scaled, ys)
        self.fitted_ = True
        return self

    def predict(self, xs: list[float | None]) -> list[float]:
        if not self.fitted_:
            raise RuntimeError("Pipeline pehle train data par fit karo.")
        filled = self.imputer.transform(xs)
        scaled = self.scaler.transform(filled)
        return self.model.predict(scaled)


def main() -> None:
    pipe = Pipeline().fit(TRAIN_X, TRAIN_Y)
    print(f"Imputer median (train se): {pipe.imputer.median_}")
    print(f"Scaler mean/std (train se): {pipe.scaler.mean_:.4f} / {pipe.scaler.std_:.4f}")
    print(f"Model slope/intercept: {pipe.model.slope_:.4f} / {pipe.model.intercept_:.4f}")
    for x in [8.0, None, 2.0]:
        print(f"x = {x} -> prediction {pipe.predict([x])[0]:.2f} (asal qanoon y = 3x)")
    # Ajeeb test value pipeline ke seekhe numbers nahi badalti.
    before = (pipe.imputer.median_, pipe.scaler.mean_, pipe.scaler.std_)
    pipe.predict([1000.0])
    after = (pipe.imputer.median_, pipe.scaler.mean_, pipe.scaler.std_)
    print(f"x = 1000 ke baad bhi train numbers wohi: {before == after}")
    print(f"sqrt(2) = {math.sqrt(2):.4f} — scaler ka std yehi hona chahiye tha.")


if __name__ == "__main__":
    main()
