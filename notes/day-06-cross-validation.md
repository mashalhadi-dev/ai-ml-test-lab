# Day 06 — Cross-Validation

**Aaj kya seekha:** Day 02 ka ek train/test split qismat par munhasir
hai — asaan test samples aa jayein to score phool jata hai. K-fold
cross-validation mein data k hisson mein bantta hai, har hissa ek baar
test banta hai aur baqi train. Har sample exactly ek baar test hota
hai, aur k scores ka mean ek split ke number se zyada bharosay wala
andaza hai. Saath std (phailao) batata hai ke result kitna stable hai.

**Example:** 20 samples, do clusters lekin darmiyan mein overlap
(4.5–5.5 walay mushkil samples), saada nearest-centroid classifier:

- Ek hi split (aakhri 4 test): **100%** — qismat se sab sahi, model
  perfect laga, halanke overlap maujood hai
- 5-fold CV: fold scores 100%, 75%, 100%, 100%, 100%
- Mean **95.0%**, std **10.0%** — asal tasveer: model acha hai lekin
  perfect nahi, aur ek fold mein overlap ne pakda

Ek split ne 100% ka dhoka diya; CV ne har sample ko test kar ke woh
galti dhoond li jo lucky split mein chhup gayi thi.

**Sahi tareeqa:**
1. Model compare karna ho to ek split par faisla mat karo — k-fold CV
   (aam tor par k=5 ya 10) ka mean dekho.
2. Mean ke saath std bhi report karo: bara std matlab result split par
   munhasir hai, bharosa kam karo.
3. Shuffle ke liye seed fix karo, taake folds har run mein wahi rahein
   aur result dobara paida ho sake.
4. Class imbalance ho to stratified folds use karo (Day 02 wali baat
   har fold par), warna kisi fold mein minority class ghayab ho sakti hai.
5. Final test set alag rakho — CV model chunne ke liye hai, aakhri
   imtihan phir bhi unseen data par hota hai.

**Yaad rakhne wali line:** Ek split qismat hai, cross-validation
saboot — har sample ko ek baar imtihan do, phir mean par bharosa karo.

Code: `experiments/day06_cross_validation.py`
Test: `tests/test_day06_cross_validation.py`
