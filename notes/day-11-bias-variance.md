# Day 11 — Bias-Variance Tradeoff

**Aaj kya seekha:** Har model ki ghalti teen hisson mein bantti
hai: **total error = bias² + variance + irreducible noise**.
Bias matlab model itna saada hai ke asal pattern pakar hi nahi
sakta (underfitting) — data zyada karne se bhi ye ghalti nahi
jati. Variance matlab model itna flexible hai ke training data ke
noise ko bhi pattern samajh leta hai (overfitting, Day 03) —
training set badlo to predictions boht badal jati hain. Noise woh
shor hai jo data mein hai aur koi model khatam nahi kar sakta.
Model ki complexity barhane se bias girta hai lekin variance
barhta hai; sab se acha model woh hai jahan dono ka majmua sab se
kam ho.

**Example:** Asal function y = x², 200 noisy training sets
(noise sigma = 0.3, is liye irreducible error 0.09), mukhtalif
degree ke polynomial:

- Degree 0 (sirf average) aur degree 1 (seedhi line): bias²
  **0.107** — curve pakar hi nahi sakte, total error **0.20+**
- Degree 2 (asal shakal jaisi): bias² taqreeban **0**, variance
  **0.013**, total **0.1035** — sab se kam
- Degree 5: bias² **0.0002**, lekin variance **0.026**, total
  **0.116**
- Degree 9: bias² **0.0003**, variance **0.044** (degree 2 se
  3 guna se zyada), total **0.134** — bias khatam karne ke chakkar
  mein variance ne total error barha diya

**Sahi tareeqa:**
1. Train error kam aur test error zyada ho to variance ka masla
   hai (overfitting) — model saada karo, zyada data lao, ya
   regularization lagao.
2. Train aur test dono ka error zyada aur qareeb ho to bias ka
   masla hai (underfitting) — model ko zyada capacity do ya
   behtar features banao.
3. Complexity andaze se mat chuno — cross-validation (Day 06) se
   woh point dhondo jahan total error sab se kam ho.
4. Noise wali had yaad rakho: total error kabhi irreducible noise
   se neeche nahi ja sakta; us se neeche train error matlab model
   noise rat raha hai.

**Yaad rakhne wali line:** Degree (complexity) chunna matlab bias
aur variance ke darmiyan tawazun chunna hai — sab se saada bhi
ghalat, sab se complex bhi ghalat.

Code: `experiments/day11_bias_variance.py`
Test: `tests/test_day11_bias_variance.py`
