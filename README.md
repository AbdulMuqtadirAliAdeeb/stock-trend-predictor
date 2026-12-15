# Stock Trend Predictor

This is a 2026 rebuild of an older project of mine.

Can price and volume history tell you whether a stock will close higher tomorrow? I tried this on 7 large US stocks from 2015 up to the latest trading day, comparing LSTM, Logistic Regression, Gradient Boosting and Random Forest against a majority-class baseline using 5-fold time-series cross-validation.

```
pip install -r requirements.txt
python predict.py
```
The script saves metrics and plots to `results/`. This is a learning project, so please don't trade on it.

## Results

Mean of 5 folds on 20,895 rows, 30 January 2015 to 11 December 2026. Each run downloads fresh data, so your numbers will differ a little.

| Model | Accuracy | F1 |
|---|---|---|
| Majority baseline | 0.528 | 0.691 |
| Logistic Regression | 0.523 | 0.618 |
| Random Forest | 0.523 | 0.636 |
| Gradient Boosting | 0.516 | 0.604 |
| LSTM | 0.512 | 0.592 |

None of the models beat always guessing the more common direction, even after I added S&P 500 and VIX features.
