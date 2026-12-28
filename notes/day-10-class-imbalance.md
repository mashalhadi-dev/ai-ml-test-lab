# Day 10 — Class Imbalance

**Aaj kya seekha:** Fraud, bemaari, spam — asal maslon mein ek
class boht aam hoti hai aur doosri boht nadir (class imbalance).
Yahan accuracy sab se bada dhoka hai: jo model hamesha majority
class kahe, us ki accuracy oonchi lagti hai lekin woh nadir class
kabhi pakarta hi nahi — aur wahi class asal mein matter karti hai.
Hal teen hain: sahi metric (balanced accuracy, per-class recall),
class weights (nadir class ki ghalti ko training mein zyada wazan),
aur resampling (oversampling se minority ki copies, undersampling
se majority kam). Har hal ki qeemat hai — copies nayi maloomat
nahi laatin, undersampling data phenk deta hai.

**Example:** 100 transactions — 95 asal (0), 5 fraud (1):

- Hamesha "fraud nahi" kehne wala model: accuracy **95%**, fraud
  recall **0**, balanced accuracy **50%** — coin toss jitna
- 4/5 fraud pakarne wala model (5 jhoote alarm ke saath):
  accuracy **94%**, lekin balanced accuracy **87.4%** —
  accuracy kam, asal kaam zyada
- Class weights: asal **0.526**, fraud **10.0** — fraud ki ek
  ghalti asal ki ghalti se **19 guna** mehngi
- Oversampling: 100 → **190** rows (95/95), lekin 90 fraud rows
  unhi 5 ki copies hain — model rat sakta hai (Day 03 overfitting)
- Undersampling: 100 → **10** rows (5/5) — 90 asal rows zaya

**Sahi tareeqa:**
1. Imbalanced data par accuracy akeli kabhi mat dekho — balanced
   accuracy aur har class ki recall dekho (Day 04 precision/recall
   ke saath).
2. Pehle class weights try karo — data phenkna ya copy karna nahi
   parta, sirf ghalti ki qeemat badal jati hai.
3. Resampling karna ho to sirf **train** data par. Test data asal
   duniya jaisa (95/5) rakho, warna evaluation jhoot bolegi — ye
   Day 01 wali leakage hai, bas doosri shakal mein.
4. Oversampling ki copies ko nayi maloomat mat samjho; model
   unhi chand minority examples ko rat sakta hai.
5. Undersampling tab jab majority data boht zyada ho aur phenkne
   ki qeemat kam ho.

**Yaad rakhne wali line:** 95% accuracy wala model fraud ek bhi
nahi pakar raha ho sakta hai — balanced accuracy dekho, aur
resampling sirf train par karo.

Code: `experiments/day10_class_imbalance.py`
Test: `tests/test_day10_class_imbalance.py`
