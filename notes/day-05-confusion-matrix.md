# Day 05 — Confusion Matrix

**Aaj kya seekha:** Day 04 binary tha (spam ya nahi). Jab classes 2 se
zyada hon to ek accuracy number ye nahi batata ke model *kahan* galti
kar raha hai. Confusion matrix ek table hai: rows = asal class,
columns = prediction, diagonal = sahi jawab, diagonal se bahar =
confusion. Wahi off-diagonal cells batati hain ke theek kya karna hai.

**Example:** 30 photos — 10 cat, 10 dog, 10 bird:

| true\pred | bird | cat | dog |
|-----------|------|-----|-----|
| bird | 7 | 0 | 3 |
| cat | 0 | 8 | 2 |
| dog | 2 | 1 | 7 |

- Accuracy: 73.3% (22/30 sahi) — sirf itna pata chala
- Sab se bari confusion: asal bird ko 3 baar dog kaha gaya
- Row-normalized: bird ka 30% dog ban gaya, cat ka 80% sahi raha
- Per-class: dog ki precision 0.58 (12 predictions mein 7 sahi),
  cat ki recall 0.80, bird aur dog ki recall 0.70

Yani masla "model kamzor hai" nahi — masla bird vs dog ki pehchan hai.
Agla qadam wahi features/data theek karna hai, poora model dobara nahi.

**Sahi tareeqa:**
1. Multi-class maslay mein accuracy ke saath hamesha confusion matrix
   dekho — galti ka pattern wahi nazar aata hai.
2. Row-normalize kar ke parho ("bird ka 30% dog"), taake class sizes
   mukhtalif hon tab bhi comparison saaf rahe.
3. Sab se bari off-diagonal cell pehle theek karo; wahi sab se sasta
   improvement hai.
4. Har class ki precision/recall alag dekho — ek class doosri ki
   galtiyon ka bojh utha sakti hai (dog ki precision is liye giri).

**Yaad rakhne wali line:** Accuracy kehti hai kitna sahi, confusion
matrix kehti hai kahan galat — theek karne ke liye doosri baat chahiye.

Code: `experiments/day05_confusion_matrix.py`
Test: `tests/test_day05_confusion_matrix.py`
