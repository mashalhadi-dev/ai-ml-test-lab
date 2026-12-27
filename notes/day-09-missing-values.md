# Day 09 — Missing Values

**Aaj kya seekha:** Asal data mein kuch values hoti hi nahi —
user ne age nahi likhi, form adhoora reh gaya (Python mein None).
Model None par hisaab nahi kar sakta, to khaali jagah bharni
parti hai (imputation). Do aam hal chup chaap data bigaad dete
hain: row drop karne se data kam aur biased ho sakta hai, aur 0
bharna jhoot hai — age mein 0 ka matlab newborn, average gir
jata hai. Sahi hal mean ya median bharna hai, jo train data se
seekha jaye. Mean bharne se average wahi rehta hai lekin
variance (phailao) sikud jata hai, kyunke bhari hui values
bilkul center par hoti hain. Median outlier se mehfooz hai.

**Example:** Train ages [22, 24, None, 26, 28, None, 90] — do
missing, ek 90 saal ke buzurg:

- Asal values ka mean **38**, median **26** — buzurg ne mean
  kheench liya, median typical age ke qareeb raha
- 0 bharne se mean gir kar **27.14** — model samjhega do
  newborn bhi hain
- Mean (38) bharne se mean wahi **38** raha, lekin variance
  **680** se sikud kar **485.7** ho gaya — data asal se zyada
  "centered" lagne laga
- Test ages [60, None, 70] train ke median se bhare:
  [60, 26, 70]. Test ka apna mean (65) use karna leakage hota
  (Day 01) — aur asal mein test row akeli aati hai, us ka mean
  hota hi nahi
- Missing indicator [0, 0, 1, 0, 0, 1, 0] — kis ne age nahi
  likhi, ye bhi ek maloomat hai

**Sahi tareeqa:**
1. Numeric column mein aam tor par median bharo — outlier usay
   kheench nahi sakta. Mean tab jab data saaf aur symmetric ho.
2. Fill value sirf train data se seekho (Day 01 leakage wali
   baat); test par wahi value lagao, test se kuch mat seekho.
3. 0 sirf tab bharo jab 0 asal mein "kuch nahi" ka matlab ho
   (maslan purchases ki tadaad) — age, income, temperature mein
   kabhi nahi.
4. Missing hona khud signal ho (income na batana) to indicator
   column add karo; warna imputation woh pattern mita deti hai.
5. Column zyada tar missing ho to bharna andaza hai — column
   drop karne ya data dobara jama karne ka socho.

**Yaad rakhne wali line:** Missing value ko 0 bharna jhoot hai —
median train se seekh kar bharo, aur missing hona signal ho to
indicator column bhi do.

Code: `experiments/day09_missing_values.py`
Test: `tests/test_day09_missing_values.py`
