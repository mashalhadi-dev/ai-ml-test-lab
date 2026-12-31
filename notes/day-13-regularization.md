# Day 13 — Regularization

## Aaj kya seekha

Model ko sirf train data ki ghalti kam karne par lagao to woh
noise ko bhi yaad kar leta hai — yehi overfitting hai (Day 03).
Regularization loss mein ek sazaa jor deti hai: weight jitna bara,
sazaa utni zyada (`lambda * w^2`). Lambda (λ) is sazaa ki taqat
tay karta hai. Lambda zero ho to koi rok nahi; lambda boht bara
ho to weight zero ke qareeb dab jata hai aur model seekhna band
kar deta hai (underfitting). Darmiyan mein ek munasib lambda hota
hai jahan model noise chhorta hai lekin asal qanoon pakarta hai.

## Example

Asal qanoon `y = 2x` hai, lekin train data mein noise mila hai:

- `lambda = 0`: weight **2.4** ban gaya — model ne noise ko asal
  samajh liya. Train MSE 0.825 (sab se kam), lekin saaf test data
  par MSE 0.747.
- `lambda = 1.5`: weight wapas **2.0** par aa gaya. Train MSE
  barh kar 1.125 ho gaya, lekin test MSE **0** ho gaya.
- `lambda = 7.5`: weight 1.2 tak dab gaya, test MSE 2.987 —
  ab sazaa khud nuqsan ban gayi.
- `lambda = 100`: weight taqreeban zero, model band.

Formula bhi seedha hai: `w = sum(x*y) / (sum(x^2) + lambda)`.
Lambda denominator mein hai, is liye lambda barha to weight
hamesha chhota hota hai — test mein yehi prove kiya hai.

## Sahi tareeqa

- Regularization train score behtar karne ke liye nahi hoti;
  train MSE thora barhna normal hai. Faisla hamesha test /
  cross-validation (Day 06) par karo.
- Lambda guess mat karo — chand values try kar ke woh chuno jis
  par validation error sab se kam ho. Boht chhota lambda matlab
  overfitting waisa ka waisa, boht bara matlab underfitting.
- Feature scaling (Day 07) yahan bhi zaroori hai: sazaa weight ke
  size par lagti hai, is liye bare scale wale feature ko na-insafi
  ki sazaa mil sakti hai agar scale barabar na ho.

## Yaad rakhne wali line

Regularization train par thori qurbani hai taake naye data par
jeet ho — lambda munasib ho to noise chhootta hai, qanoon rehta hai.
