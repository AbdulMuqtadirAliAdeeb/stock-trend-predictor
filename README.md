# Stock Trend Predictor

This is a 2026 rebuild of an older project of mine.

Can price and volume history tell you whether a stock will close higher tomorrow? I tried this on 7 large US stocks (2015 to 2024), comparing LSTM, Gradient Boosting and Random Forest against a majority-class baseline using 5-fold time-series cross-validation.

```
pip install -r requirements.txt
python predict.py
```
The script saves metrics and plots to `results/`. This is a learning project, so please don't trade on it.

## Results (mean of 5 folds, 17,472 rows)

| Model | Accuracy | F1 |
|---|---|---|
| Majority baseline | 0.528 | 0.691 |
| Random Forest | 0.517 | 0.636 |
| LSTM | 0.516 | 0.613 |
| Gradient Boosting | 0.506 | 0.609 |

None of the models beat always guessing the more common direction. These features don't seem to say much about the next day.
