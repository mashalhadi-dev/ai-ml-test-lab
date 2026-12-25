# Day 07 — Feature Scaling

**Aaj kya seekha:** Features ki units alag hoti hain — age saalon
mein (22–60), income rupayon mein (40,000–65,000). Distance-based
model (kNN, centroid, SVM) aur gradient descent mein bari values
wala feature chhote ko daba deta hai: faisla sirf income karta hai,
age jaise hai hi nahi. Standardization (z-score) har feature se us
ka mean ghata kar std se taqseem karta hai — har feature ka mean 0,
std 1, aur dono barabar wazan se bolte hain.

**Example:** 8 train points, do groups — young (class 0, age 22–30)
aur senior (class 1, age 52–60), dono ki income milti-julti.
Query: 26 saal, income 50,900 — saaf class 0.

- Bina scaling (1-NN): **class 1, ghalat** — sab se qareeb point
  [55 saal, 51,000] nikla, kyunke income mein sirf 100 rupay ka farq
  age ke 29 saal par bhari par gaya
- Scaling ke baad: **class 0, sahi** — sab se qareeb [25 saal, 50,000]
- Train means: age 41.25, income 52,625; stds: age 15.30, income 7,615

Wahi data, wahi model — sirf scale theek kiya, jawab theek ho gaya.

**Sahi tareeqa:**
1. Distance ya gradient wala model ho (kNN, SVM, logistic/linear
   regression, neural net) to pehle scale karo. Tree models
   (decision tree, random forest) ko scaling ki zaroorat nahi —
   woh sirf "bara ya chhota" dekhte hain, faasla nahi.
2. Scaler sirf train data par fit karo, phir wahi mean/std test par
   lagao (Day 01 leakage wali baat). Pipeline mein ye khud ho jata hai.
3. Standardization aam default hai; min-max (0–1) tab jab range
   band rakhni ho, lekin outliers use daba dete hain.
4. Constant feature (std 0) ko sambhalo — taqseem phat sakti hai,
   aur woh feature waise bhi koi farq nahi batata.

**Yaad rakhne wali line:** Bari unit wala feature chhote ko kha jata
hai — model se pehle scale barabar karo, phir dono ki suno.

Code: `experiments/day07_feature_scaling.py`
Test: `tests/test_day07_feature_scaling.py`
