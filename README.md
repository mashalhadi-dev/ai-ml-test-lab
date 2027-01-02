# AI/ML Test Lab

Daily, small, tested AI/ML and Data Engineering experiments by Muhammad Mashal Hadi.

Har roz ek chhota experiment, ek test, aur Roman Urdu mein ek short note.
Goal: 31 January 2027 tak apna AI/ML test system banana — sirf parhna nahi,
code likh kar, test kar ke, samajhna.

## Structure

- `experiments/` — har din ka chhota, runnable experiment
- `tests/` — har experiment ka test, taake result guess na ho, prove ho
- `notes/` — Roman Urdu mein roz ka note: aaj kya seekha

## Experiments

| Day | Topic | Note |
|-----|-------|------|
| 01 | Data Leakage: scaler ko train data par fit karo, poori data par nahi | [notes/day-01-data-leakage.md](notes/day-01-data-leakage.md) |
| 02 | Train/Test Split: shuffle + seed, aur stratified split se class ratio mehfooz | [notes/day-02-train-test-split.md](notes/day-02-train-test-split.md) |
| 03 | Overfitting: degree barhi to train error gira, test error 460 guna barh gaya | [notes/day-03-overfitting.md](notes/day-03-overfitting.md) |
| 04 | Precision/Recall: 95% accuracy, 0 recall — accuracy ka dhoka aur threshold trade-off | [notes/day-04-precision-recall.md](notes/day-04-precision-recall.md) |
| 05 | Confusion Matrix: accuracy 73%, lekin asal masla bird ko dog kehna hai | [notes/day-05-confusion-matrix.md](notes/day-05-confusion-matrix.md) |
| 06 | Cross-Validation: ek split 100% ka dhoka, 5-fold mean 95% ± 10% asal tasveer | [notes/day-06-cross-validation.md](notes/day-06-cross-validation.md) |
| 07 | Feature Scaling: income ke 100 rupay age ke 29 saal ko hara gaye, z-score ne theek kiya | [notes/day-07-feature-scaling.md](notes/day-07-feature-scaling.md) |
| 08 | Encoding: label encoding ne shehron ko jhooti tartib di, one-hot ne har jora barabar faasle par khara kiya | [notes/day-08-encoding.md](notes/day-08-encoding.md) |
| 09 | Missing Values: 0 bharne se mean 38 se 27 gir gaya, median train se seekh kar bharna sahi hal | [notes/day-09-missing-values.md](notes/day-09-missing-values.md) |
| 10 | Class Imbalance: 95% accuracy, 0 fraud pakra — balanced accuracy 50% ne dhoka khola | [notes/day-10-class-imbalance.md](notes/day-10-class-imbalance.md) |
| 11 | Bias-Variance: degree 1 ka bias² 0.107, degree 9 ka variance 3 guna — degree 2 ka total error sab se kam | [notes/day-11-bias-variance.md](notes/day-11-bias-variance.md) |
| 12 | Learning Rate: lr 0.01 ko 283 qadam, lr 0.1 ko 26 — aur lr 1.1 par loss phat gaya | [notes/day-12-learning-rate.md](notes/day-12-learning-rate.md) |
| 13 | Regularization: bina sazaa weight 2.4 (noise yaad), lambda 1.5 par wapas 2.0 aur test MSE 0 | [notes/day-13-regularization.md](notes/day-13-regularization.md) |
| 14 | Pipelines: imputer → scaler → model ek dabbe mein, train numbers jamay — x=1000 bhi unhein na badal saka | [notes/day-14-pipelines.md](notes/day-14-pipelines.md) |
| 15 | Data Validation: 10 rows mein 6 kharab wajah ke saath ruki — age -5, income "60k", sheher "Lahor", duplicate id | [notes/day-15-data-validation.md](notes/day-15-data-validation.md) |

## Run

```bash
python3 -m unittest discover -s tests -v
python3 experiments/day01_data_leakage.py
```

No external dependencies — sirf Python standard library, taake har experiment
kahin bhi, bina setup ke chal jaye.
