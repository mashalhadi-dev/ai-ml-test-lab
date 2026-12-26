# Day 08 — Encoding

**Aaj kya seekha:** Model sirf numbers samajhta hai, lekin sheher,
rang jaise features words (categorical) hote hain. Sab se asan hal
label encoding hai — Karachi=0, Lahore=1, Talagang=2 — lekin ye
model ko ek jhooti tartib sikha deta hai: jaise Talagang, Karachi
se "bara" hai aur Karachi–Talagang ka faasla Lahore–Talagang se
dugna hai. Shehron (nominal data) mein aisi koi tartib hoti hi
nahi; distance ya linear model usi jhoot par faisla kar deta hai.
One-hot encoding har category ko apna column deta hai (apni jagah
1, baaki 0) — koi kisi se bara ya qareeb nahi, har jora barabar
faasle par.

**Example:** Train sheher Lahore, Karachi, Talagang (categories
train se seekhi, sorted):

- Label encoding: Karachi=0, Lahore=1, Talagang=2 — faasla
  Karachi–Talagang **2**, Lahore–Talagang **1**. Ye dugna faasla
  alphabet ki majboori hai, haqeeqat nahi
- One-hot: Karachi=[1,0,0], Lahore=[0,1,0], Talagang=[0,0,1] —
  har jore ka faasla **√2 ≈ 1.414**, barabar
- Test mein unseen sheher "Islamabad" aaya to all-zero row
  [0,0,0] — crash nahi, naya column bhi nahi, shape wahi
- Size S/M/L par ordinal encoding [0,1,2] sahi hai, kyunke wahan
  tartib asal hai

**Sahi tareeqa:**
1. Nominal category (sheher, rang, product type) par one-hot;
   label encoding sirf tree models mein chal sakta hai, kyunke
   woh faasla nahi dekhte — phir bhi soch kar.
2. Tartib asal ho (S < M < L, low < medium < high) to ordinal
   encoding — wahan order wala number sach bolta hai.
3. Categories sirf train data se seekho (Day 01 leakage wali
   baat); test ki unseen category ko all-zero row do, warna
   columns ki tadaad badal jayegi aur model tootega.
4. Categories hazaaron hon (user ID, pin code) to one-hot phat
   jata hai — wahan frequency/target encoding ya embeddings
   lagte hain, ye aage ka topic hai.

**Yaad rakhne wali line:** Nominal data ko number dena model ko
jhooti tartib sikhana hai — tartib asal ho to ordinal, warna
one-hot.

Code: `experiments/day08_encoding.py`
Test: `tests/test_day08_encoding.py`
