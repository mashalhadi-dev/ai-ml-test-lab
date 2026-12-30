"""Day 12 — Learning rate (qadam kitna bara ho?).

Gradient descent har qadam par w ko us simt le jata hai jahan loss
kam hota hai, lekin qadam ka size learning rate tay karti hai:

    w_naya = w - learning_rate * gradient

- Learning rate boht chhoti: har qadam sahi simt mein, lekin itna
  chhota ke manzil tak pohanchne mein hazaron qadam lag jayen.
  Training "chal rahi hai" lekin waqt zaya ho raha hai.
- Learning rate munasib: chand qadmon mein manzil ke qareeb.
- Learning rate boht bari: qadam manzil se aage nikal jata hai,
  agli dafa wapas us se bhi zyada door — loss kam honay ke bajaye
  barhta jata hai (divergence). Model seekhta nahi, phat jata hai.

Is experiment mein loss sab se saada shakal mein hai:
f(w) = (w - 3)^2, yani sahi jawab w = 3 hai aur gradient
2 * (w - 3). Har qadam par ghalti (w - 3) ek factor se gunah
hoti hai: (1 - 2 * learning_rate). Isi ek factor se sab samajh
aata hai — factor 1 ke qareeb ho to sust, 0 ke qareeb ho to tez,
aur size mein 1 se bara ho jaye to ghalti har qadam barhti hai.
"""

from __future__ import annotations


TARGET = 3.0


def loss(w: float) -> float:
    """Loss: sahi jawab se faasle ka square."""
    return (w - TARGET) ** 2


def gradient(w: float) -> float:
    """Loss ka gradient: d/dw (w - 3)^2 = 2 * (w - 3)."""
    return 2.0 * (w - TARGET)


def gradient_descent(
    start: float = 0.0,
    learning_rate: float = 0.1,
    steps: int = 50,
) -> list[float]:
    """Gradient descent chalao; har qadam ke baad ki w ki list do.

    List ka pehla element start hai, phir har qadam ke baad ki
    value — taake safar pura nazar aaye, sirf manzil nahi.
    """
    if learning_rate <= 0:
        raise ValueError("Learning rate musbat honi chahiye.")
    if steps < 0:
        raise ValueError("Steps manfi nahi ho sakte.")
    w = start
    history = [w]
    for _ in range(steps):
        # Asal qadam: gradient ki mukhalif simt, size learning rate.
        w = w - learning_rate * gradient(w)
        history.append(w)
    return history


def steps_to_reach(
    tolerance: float = 0.01,
    learning_rate: float = 0.1,
    start: float = 0.0,
    max_steps: int = 10000,
) -> int | None:
    """Kitne qadam mein |w - 3| tolerance se kam ho jata hai?

    Agar max_steps tak na pohanche (sust rate ya divergence) to
    None — ye "nahi pohancha" bhi ek jawab hai, chupana nahi.
    """
    if tolerance <= 0:
        raise ValueError("Tolerance musbat honi chahiye.")
    history = gradient_descent(start, learning_rate, max_steps)
    for step, w in enumerate(history):
        if abs(w - TARGET) < tolerance:
            return step
    return None


if __name__ == "__main__":
    print("Loss f(w) = (w - 3)^2, shuruaat w = 0, sahi jawab w = 3\n")
    print(f"{'lr':>6} {'50 qadam baad w':>16} {'loss':>12}  haal")
    for lr in (0.01, 0.1, 0.5, 0.9, 1.0, 1.1):
        final_w = gradient_descent(learning_rate=lr, steps=50)[-1]
        if lr < 0.05:
            haal = "sust — sahi simt, lekin manzil door"
        elif lr < 0.9:
            haal = "munasib — manzil ke qareeb"
        elif lr < 1.0:
            haal = "dolti hui — har qadam manzil ke doosri taraf"
        elif lr == 1.0:
            haal = "hamesha dolti — loss kabhi kam nahi hota"
        else:
            haal = "diverge — loss phat gaya"
        print(f"{lr:>6} {final_w:>16.4f} {loss(final_w):>12.4f}  {haal}")

    print("\n|w - 3| < 0.01 tak pohanchne ke qadam:")
    for lr in (0.01, 0.1, 0.5):
        print(f"  lr={lr}: {steps_to_reach(learning_rate=lr)} qadam")
    print(f"  lr=1.1: {steps_to_reach(learning_rate=1.1)} (kabhi nahi)")

    print("\nHar qadam par ghalti (1 - 2*lr) se gunah hoti hai.")
    print("Factor 1 ke qareeb = sust, 0 ke qareeb = tez,")
    print("size mein 1 se bara = har qadam ghalti barhti hai.")
