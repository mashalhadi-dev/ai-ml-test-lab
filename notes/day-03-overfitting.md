# Day 03 — Overfitting

**Aaj kya seekha:** Overfitting matlab model asal pattern seekhne ke
bajaye train data ka noise bhi yaad kar le. Train score zabardast,
lekin naya data aate hi score gir jata hai — past paper ratta karne
walay student ki tarah, sawal badla to fail.

**Example:** Asal relation seedha hai, `y = 2x + 1`, thoday noise ke
saath, sirf 15 train points. Polynomial ki degree barhai to:

| Degree | Train MSE | Test MSE |
|--------|-----------|----------|
| 1 | 0.117 | 0.080 |
| 3 | 0.103 | 0.093 |
| 5 | 0.086 | 0.375 |
| 7 | 0.052 | 36.891 |

Degree 7 ne train data sab se behtar fit kiya, lekin unseen test data
par us ka error 460 guna se zyada hai. Model ne pattern nahi, noise yaad
kiya tha.

**Sahi tareeqa:**
1. Train score par kabhi akela bharosa na karo — hamesha unseen test
   data par check karo (Day 02 wala split isi liye hai).
2. Model utna hi complex rakho jitna data aur pattern demand kare.
   Zyada flexibility hamesha behtari nahi hoti.
3. Train aur test error ka gap barhta jaye to samjho overfitting ho
   raha hai: model simple karo, zyada data lao, ya regularization
   lagao (aane walay dinon mein).

**Yaad rakhne wali line:** Jo model noise yaad kar le, woh pattern
bhool jata hai.

Code: `experiments/day03_overfitting.py`
Test: `tests/test_day03_overfitting.py`
