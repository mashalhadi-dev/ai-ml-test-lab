# Day 01 — Data Leakage

**Aaj kya seekha:** Data leakage matlab model ko woh information de dena jo
asal prediction ke waqt nahi milegi. Is se test score jhoota acha lagta hai,
lekin asal duniya mein model fail ho jata hai.

**Example:** Scaler ko poori data (train + test) par fit karna leakage hai,
kyunke scaler test data pehle hi dekh leta hai.

**Sahi tareeqa:**
1. Pehle train/test split karo.
2. Scaler sirf train data par fit karo.
3. Wahi scaler test data par apply karo.

**Yaad rakhne wali line:** Jo cheez test se seekhi, woh test nahi raha.

Code: `experiments/day01_data_leakage.py`
Test: `tests/test_day01_data_leakage.py`
