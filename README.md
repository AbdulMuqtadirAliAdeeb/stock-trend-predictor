# Stock Trend Predictor
Rebuilt in 2026 as a reimplementation of an earlier project.

Predicts next-day direction for 7 large US stocks (2015 to 2024). Compares LSTM, Gradient Boosting and Random Forest against a majority-class baseline using 5-fold time-series cross-validation.

```
pip install -r requirements.txt
python predict.py
```
Metrics and plots are written to `results/`. Not financial advice.
## Results (mean of 5 folds, 17,472 rows)

| Model | Accuracy | F1 |
|---|---|---|
| Majority baseline | 0.528 | 0.691 |
| Random Forest | 0.517 | 0.636 |
| LSTM | 0.516 | 0.613 |
| Gradient Boosting | 0.506 | 0.609 |

No model beat the majority baseline, which suggests these price and volume features carry little next-day signal.
