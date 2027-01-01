# Day 14 — Pipelines

## Aaj kya seekha

Model akela nahi chalta. Pehle missing values bharne parte hain
(Day 09), phir feature scale karna parta hai (Day 07), tab model
seekhta hai. Ye steps alag alag haath se karo to do ghaltiyan
aam hain: scaler/imputer poori data par fit kar ke test ki
maloomat leak kar dena (Day 01), ya train aur naye data par
alag tareeqa laga dena.

Pipeline saare steps ko ek tartib mein bandh deti hai:

```
raw x -> median imputer -> standard scaler -> linear model
```

Pipeline sirf train data par fit hoti hai. Har step apne numbers
train se seekhta hai aur woh numbers jam jate hain. Naya data
aaye to wohi jame hue numbers lagte hain — test data kitna bhi
ajeeb ho, pipeline ke seekhe hue numbers nahi badalte.

## Example

Asal qanoon `y = 3x` hai, train x hai `[2, 4, missing, 6]`:

- Imputer ne train ka median **4** seekha, missing wahan bhara.
- Scaler ne bhare hue `[2, 4, 4, 6]` ka mean **4** aur std
  **sqrt(2) ≈ 1.414** seekha.
- Model ne scaled data par line seekhi.
- Naye `x = 8` par prediction **24** — asal qanoon ke mutabiq.
- `x = missing` par bhi jawab mila: **12** (median 4 × 3),
  kyunke imputer pipeline ke andar hai.
- `x = 1000` predict karne ke baad bhi median/mean/std wohi
  rahe — test ne train numbers ko haath nahi lagaya. Yehi
  leakage se bachao hai, aur test mein yehi prove kiya hai.

Tartib bhi lazmi hai: scaler akela missing value par error deta
hai, is liye imputer pehle aata hai, scaler baad mein.

## Sahi tareeqa

- Preprocessing aur model ko hamesha ek pipeline mein bandho;
  fit sirf train data par, phir poori pipeline ko test / naye
  data par chalao. Cross-validation (Day 06) mein bhi har fold
  ke andar pipeline dobara fit hoti hai — bahar fit karna
  leakage hai.
- Pipeline ko ek cheez samajh kar save/deploy karo, taake asal
  duniya ka data bilkul usi raaste se guzre jis se train data
  guzra tha.
- Naya step jorna ho (encoding Day 08, regularization Day 13)
  to pipeline ke andar joro, haath se alag script mein nahi.

## Yaad rakhne wali line

**Pipeline matlab: train par seekho, har jagah wohi jame hue
numbers lagao — test ko seekhne mein shamil kabhi mat karo.**
