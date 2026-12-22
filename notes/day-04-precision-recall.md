# Day 04 — Precision aur Recall

**Aaj kya seekha:** Accuracy akeli jhoot bol sakti hai, khaas tor par
jab classes imbalanced hon. Precision aur recall do alag sawal hain:
precision = "positive kaha, kitna sahi tha?" (galat alarm), recall =
"asal positives mein se kitne pakde?" (choote hue). Dono ke darmiyan
trade-off hai, aur sahi balance masla decide karta hai.

**Example:** 100 emails, 5 spam, 95 normal. Lazy model har email ko
"spam nahi" kehta hai:

- Accuracy: 95% — zabardast lagti hai
- Precision: 0.00, Recall: 0.00, F1: 0.00 — ek bhi spam nahi pakda

Phir asal scores par threshold badal kar dekha:

| Threshold | Precision | Recall |
|-----------|-----------|--------|
| 0.30 | 0.62 | 1.00 |
| 0.50 | 0.67 | 0.80 |
| 0.75 | 1.00 | 0.60 |
| 0.92 | 1.00 | 0.20 |

Threshold sakht kiya to galat alarm khatam (precision 1.00), lekin
5 spam mein se sirf 1 pakda gaya (recall 0.20).

**Sahi tareeqa:**
1. Imbalanced data par accuracy kabhi akeli mat dekho — precision,
   recall aur F1 saath rakho.
2. Pehle ye decide karo ke mehnga kya hai: galat alarm (spam filter
   mein asal email gayab) ya choota hua positive (bemari ki screening
   mein mareez choot gaya). Pehla mehnga ho to precision, doosra
   mehnga ho to recall ko tarjeeh do.
3. Threshold default 0.5 par mat chhoro — sweep kar ke apne maslay ke
   hisaab se chuno, aur choice ki wajah likh kar rakho.

**Yaad rakhne wali line:** 95% accuracy wala model bhi zero kaam ka
ho sakta hai — pehle poochho, pakda kya?

Code: `experiments/day04_precision_recall.py`
Test: `tests/test_day04_precision_recall.py`
