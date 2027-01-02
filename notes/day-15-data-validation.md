# Day 15 — Data Validation

## Aaj kya seekha

Pipeline (Day 14) tab hi sahi chalti hai jab data us shakal mein
aaye jis ki model ko umeed hai. Asal data aisa nahi hota: CSV se
number bhi string ban kar aata hai, age -5 likhi hoti hai, sheher
ke naam mein typo hota hai, ek hi id do dafa aa jati hai. Ye rows
seedha train mein jayen to model ghalat cheez seekhta hai — aur
error bhi nahi aata, is liye pata bhi nahi chalta. Chup chaap
ghalat jawab sab se khatarnak hota hai.

Data validation har row ko pehle se tay qawaneen (schema) par
parkhti hai: lazmi field maujood ho, type sahi ho, range sahi ho,
city sirf allowed list se ho, aur id duplicate na ho. Jo row pass
ho woh clean, jo fail ho woh phenki nahi jati — quarantine mein
wajah ke saath rakhi jati hai, taake baad mein dekha ja sake ke
data kahan se bigra. Model sirf clean rows par seekhta hai.

## Example

10 rows aayin, 4 saaf guzrin, 6 rukin — har ek alag wajah se:

- `age = -5` → `age_out_of_range`
- `income = -1000` → `income_negative`
- `age = "thirty"` → `age_not_a_number`
- `income = "60k"` → `income_not_a_number`
- `city = "Lahor"` (typo) → `city_not_allowed` — warna ye ek nayi
  category ban jati, Day 08 encoding ka masla.
- id 2 doosri dafa → `duplicate_id` — warna ek banda do dafa
  gin liya jata.

Clean rows ki mean income **65,000** aur mean age **32.5** aayi —
kharab rows andar hotin to ye numbers bhi bigre hue hote, aur
kisi ko khabar bhi na hoti.

Do bareek baatein test mein prove ki hain: Python mein `True`
bhi int hai, is liye `age = True` ko number nahi maana; aur NaN /
infinity bhi number nahi maane, warna average chup chaap NaN ban
jati. Aur kharab row kisi id ko "rok" nahi leti — baad mein aane
wali saaf row usi id ke saath guzar jati hai.

## Sahi tareeqa

- Validation pipeline se pehle lagao: raw data → validation →
  pipeline (Day 14). Train par bhi, aur naye data par bhi — asal
  duniya ka data train se zyada kharab hota hai.
- Fail rows phenko mat, wajah ke saath quarantine karo. Wajahen
  gin kar pata chalta hai ke data ka kaun sa source bigra hua hai.
- Schema code mein likho aur test karo, taake qawaneen khamoshi
  se badal na jayen. Nayi city asal mein add ho to pehle allowed
  list badlo, phir data guzre ga.
- Validation "theek" nahi karti, sirf rokti aur batati hai.
  Theek karna (imputation Day 09, encoding Day 08) us ke baad ka
  kaam hai — aur woh bhi sirf un rows par jo guzar chuki hon.

## Yaad rakhne wali line

**Model se pehle data ko parkho: jo row qawaneen par poori na
utre, woh wajah ke saath ruke — chup chaap andar kabhi na jaye.**
