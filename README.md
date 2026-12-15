# Stock Trend Predictor
Rebuilt in 2026 as a reimplementation of an earlier project.

Predicts next-day direction for 7 large US stocks (2015 to 2024). Compares LSTM, Gradient Boosting and Random Forest against a majority-class baseline using 5-fold time-series cross-validation.

```
pip install -r requirements.txt
python predict.py
```
Metrics and plots are written to `results/`. Not financial advice.
