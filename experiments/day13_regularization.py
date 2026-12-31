"""Day 13 — Regularization (weight ko hadd mein rakho).

Model sirf train data ki ghalti kam karne nikle to woh noise ko bhi
yaad kar leta hai (Day 03: overfitting). Regularization loss mein
ek sazaa (penalty) jor deti hai jo bare weight par lagti hai:

    total loss = data loss + lambda * w^2

- lambda = 0: koi sazaa nahi, model train data ke peeche bhagta hai.
- lambda munasib: weight thora chhota hota hai, noise ka asar kam,
  aur naye (test) data par jawab behtar ho sakta hai.
- lambda boht bara: sazaa itni zyada ke weight zero ke qareeb
  dab jata hai — model seekhna hi band kar deta hai (underfitting).

Is experiment mein asal qanoon y = 2x hai, lekin train data mein
noise hai. Bina regularization ke weight 2.4 ban jata hai — model
ne noise ko asal samajh liya. Munasib lambda weight ko wapas 2 ke
qareeb le aata hai. Train error thora barhta hai, lekin saaf test
data par error gir jata hai. Yehi sauda (trade-off) regularization
hai: train par thori qurbani, asal duniya mein faida.

Ek weight ke liye jawab seedha formula se milta hai:

    w = sum(x*y) / (sum(x^2) + lambda)

Lambda denominator mein hai — jitna bara lambda, utna chhota w.
"""

from __future__ import annotations


# Asal qanoon y = 2x hai; train y mein noise mila hua hai.
TRAIN_X = [0.5, 1.0, 1.5, 2.0]
TRAIN_Y = [2.5, 2.0, 4.5, 4.0]
# Test data saaf hai — asal duniya jaisa, jahan qanoon chalta hai.
TEST_X = [1.0, 2.0, 3.0]
TEST_Y = [2.0, 4.0, 6.0]
TRUE_WEIGHT = 2.0


def ridge_weight(xs: list[float], ys: list[float], lam: float) -> float:
    """L2 (ridge) regularization ke saath ek weight fit karo.

    lam (lambda) sazaa ki taqat hai: 0 matlab koi sazaa nahi,
    bara lam matlab weight zero ki taraf zyada dabega.
    """
    if lam < 0:
        raise ValueError("Lambda manfi nahi ho sakta.")
    if not xs or len(xs) != len(ys):
        raise ValueError("xs aur ys barabar aur khaali na hon.")
    numerator = sum(x * y for x, y in zip(xs, ys))
    denominator = sum(x * x for x in xs) + lam
    if denominator == 0:
        raise ValueError("Saare x zero hain, weight seekha nahi ja sakta.")
    return numerator / denominator


def mean_squared_error(xs: list[float], ys: list[float], w: float) -> float:
    """Diye gaye weight ki ausat square ghalti (MSE)."""
    if not xs or len(xs) != len(ys):
        raise ValueError("xs aur ys barabar aur khaali na hon.")
    return sum((y - w * x) ** 2 for x, y in zip(xs, ys)) / len(xs)


if __name__ == "__main__":
    print("Asal qanoon y = 2x, train data mein noise hai.\n")
    print(f"{'lambda':>8} {'weight':>8} {'train MSE':>10} {'test MSE':>10}  haal")
    for lam in (0.0, 0.5, 1.5, 7.5, 100.0):
        w = ridge_weight(TRAIN_X, TRAIN_Y, lam)
        train_mse = mean_squared_error(TRAIN_X, TRAIN_Y, w)
        test_mse = mean_squared_error(TEST_X, TEST_Y, w)
        if lam == 0.0:
            haal = "sazaa nahi — noise yaad kar liya"
        elif lam < 7.5:
            haal = "munasib — weight asal ke qareeb"
        elif lam < 100.0:
            haal = "zyada sazaa — weight dab gaya"
        else:
            haal = "boht zyada — model taqreeban band"
        print(f"{lam:>8} {w:>8.3f} {train_mse:>10.3f} {test_mse:>10.3f}  {haal}")

    print("\nLambda barha to train MSE barha, lekin munasib lambda par")
    print("test MSE sab se kam hua. Regularization train jeetne ke liye")
    print("nahi, naye data par jeetne ke liye hai.")
