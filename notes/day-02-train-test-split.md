# Day 02 — Train/Test Split

**Aaj kya seekha:** Model ko usi data par test karna jis par train kiya
tha, ratta hue exam jaisa hai — score acha, samajh zero. Is liye data
pehle train (seekhne ke liye) aur test (final score ke liye) mein
baant-te hain, aur test set model kabhi nahi dekhta.

**Example:** 100 students, 80 pass aur 20 fail, data order mein hai.
Baghair shuffle split karo to test mein sirf fail walay aa sakte hain.
Stratified split har class ka ratio dono hisson mein waisa hi rakhta
hai: test ke 20 mein 16 pass, 4 fail.

**Sahi tareeqa:**
1. Split sab se pehle karo — scaling, feature selection, sab baad mein
   (Day 01 ki leakage wali ghalti yahin se shuru hoti hai).
2. Shuffle lazmi karo, aur seed fix rakho taake har run mein wahi
   split mile aur results compare ho saken.
3. Classification mein stratified split use karo, khaas taur par jab
   classes unbalanced hon.

**Yaad rakhne wali line:** Test wohi hai jo model ne kabhi dekha hi nahi.

Code: `experiments/day02_train_test_split.py`
Test: `tests/test_day02_train_test_split.py`
