# Day 12 — Learning Rate

## Aaj kya seekha

Gradient descent mein simt gradient batata hai, lekin qadam ka
size learning rate tay karti hai — aur size ghalat ho to sahi simt
bhi kaam nahi karti. Rate boht chhoti ho to model sahi taraf
chalta hai lekin itna sust ke training waqt zaya karti hai. Rate
boht bari ho to har qadam manzil se aage nikal jata hai, aur ek
had se aage loss kam honay ke bajaye barhne lagta hai — isay
divergence kehte hain, model seekhta nahi, phat jata hai.

## Example

Loss `f(w) = (w - 3)^2`, shuruaat `w = 0`, sahi jawab `w = 3`:

- `lr = 0.01`: 50 qadam baad bhi manzil se 1 se zyada door —
  `|w - 3| < 0.01` tak 283 qadam lage.
- `lr = 0.1`: sirf 26 qadam mein wahi manzil, 50 qadam par loss
  taqreeban zero.
- `lr = 0.5`: ek hi qadam mein seedha `w = 3` (is saada loss ke
  liye khaas number hai, asal models mein aisa nahi hota).
- `lr = 1.0`: `w` hamesha 0 aur 6 ke darmiyan dolta raha, loss
  hamesha 9 — kabhi kam nahi hua.
- `lr = 1.1`: loss phat gaya, har qadam pehle se bara.

Wajah ek hi factor hai: har qadam par ghalti `(1 - 2 * lr)` se
gunah hoti hai. Factor 1 ke qareeb ho to sust, 0 ke qareeb ho to
tez, aur size mein 1 se bara ho jaye to ghalti har qadam barhti
hai.

## Sahi tareeqa

- Training mein loss na ghatay ya NaN ho jaye to pehla shak
  learning rate par karo — aksar wohi boht bari hoti hai.
- Loss boht ahista ghatay to rate chhoti hai; thora barha kar
  dekho, ek dam 10 guna nahi.
- Asal models mein ek hi sahi rate nahi hoti; chand values try
  kar ke loss curve dekhna hi asal tareeqa hai. Feature scaling
  (Day 07) is liye bhi madad karti hai ke ek hi rate sab features
  ke liye munasib ho jati hai.

## Yaad rakhne wali line

Simt gradient ki hai, lekin manzil learning rate tay karti hai —
chhoti rate sust, bari rate phat jati hai.
