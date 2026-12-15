"""Next-day price direction: LSTM vs Gradient Boosting vs Random Forest."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import yfinance as yf
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ"]
FEATS = ["ret1", "ret5", "ret10", "ma_gap", "vol10", "rsi", "vol_chg",
         "spy1", "spy5", "vix", "vix_chg"]  # last four describe the whole market
WINDOW = 20


def make_features(df):
    c, r = df["Close"], df["Close"].pct_change()
    up, down = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
    out = pd.DataFrame({
        "ret1": r, "ret5": c.pct_change(5), "ret10": c.pct_change(10),
        "ma_gap": c / c.rolling(20).mean() - 1, "vol10": r.rolling(10).std(),
        "rsi": up / (up + down), "vol_chg": df["Volume"].pct_change(),
        "target": (c.shift(-1) > c).astype(int),
    })
    return out.iloc[:-1].replace([np.inf, -np.inf], np.nan).dropna()  # last row has no next day


def history(ticker):
    now = pd.Timestamp.now(tz="America/New_York")
    end = now.date() + pd.Timedelta(days=int(now.hour >= 17))  # skip today until the market has closed
    raw = yf.Ticker(ticker).history(start="2015-01-01", end=str(end))
    assert len(raw) > 100, f"no data for {ticker}; rerun or check yfinance"
    raw.index = raw.index.tz_localize(None).normalize()  # VIX uses another time zone
    return raw


def load():
    spy, vix = history("SPY")["Close"], history("^VIX")["Close"]
    market = pd.DataFrame({"spy1": spy.pct_change(), "spy5": spy.pct_change(5)})
    market = market.join(pd.DataFrame({"vix": vix, "vix_chg": vix.pct_change()}))
    frames = []
    for t in TICKERS:
        f = make_features(history(t)).join(market).dropna()
        f["date"], f["ticker"] = f.index, t
        frames.append(f.reset_index(drop=True))
    return pd.concat(frames, ignore_index=True)


def windows(data, X, rows):
    """20-day sequences for the LSTM, built one ticker at a time."""
    seqs, idx = [], []
    for _, g in data.groupby("ticker"):
        ids = g.index.to_numpy()
        for j in range(WINDOW - 1, len(ids)):
            if rows[ids[j]]:
                seqs.append(X[ids[j - WINDOW + 1:j + 1]])
                idx.append(ids[j])
    return np.array(seqs), np.array(idx)


def lstm_predict(data, X, y, train, test):
    xtr, itr = windows(data, X, train)
    xte, ite = windows(data, X, test)
    order = np.argsort(data["date"].to_numpy()[itr], kind="stable")  # validation = latest dates
    model = tf.keras.Sequential([
        tf.keras.layers.Input((WINDOW, len(FEATS))), tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile("adam", "binary_crossentropy")
    model.fit(xtr[order], y[itr][order], validation_split=0.1, epochs=15, batch_size=64, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    pred = (model.predict(xte, verbose=0)[:, 0] > 0.5).astype(int)
    return y[ite], pred


def main():
    tf.keras.utils.set_random_seed(42)
    out = Path("results")
    out.mkdir(exist_ok=True)
    data = load()
    print(f"{len(data)} rows, {data.date.min():%Y-%m-%d} to {data.date.max():%Y-%m-%d}")
    y, dates = data["target"].to_numpy(), np.sort(data["date"].unique())
    rows = []
    # split on dates, so no model ever trains on the future
    for fold, (tr, te) in enumerate(TimeSeriesSplit(5, gap=1).split(dates), 1):
        train, test = data["date"].isin(dates[tr]).to_numpy(), data["date"].isin(dates[te]).to_numpy()
        X = StandardScaler().fit(data.loc[train, FEATS]).transform(data[FEATS])
        preds = {"Majority baseline": (y[test], np.full(test.sum(), int(y[train].mean() > 0.5)))}
        rf = RandomForestClassifier(300, max_depth=5, random_state=42, n_jobs=-1).fit(X[train], y[train])
        gb = GradientBoostingClassifier(max_depth=2, random_state=42).fit(X[train], y[train])
        lr = LogisticRegression(C=0.1, max_iter=1000).fit(X[train], y[train])
        preds["Logistic Regression"] = (y[test], lr.predict(X[test]))
        preds["Random Forest"] = (y[test], rf.predict(X[test]))
        preds["Gradient Boosting"] = (y[test], gb.predict(X[test]))
        preds["LSTM"] = lstm_predict(data, X, y, train, test)
        for name, (true, pred) in preds.items():
            rows.append({"fold": fold, "model": name, "accuracy": accuracy_score(true, pred),
                         "f1": f1_score(true, pred)})
        print(f"fold {fold} done")
    res = pd.DataFrame(rows)
    summary = res.groupby("model")[["accuracy", "f1"]].mean()
    print(summary)
    summary.to_csv(out / "metrics.csv")

    for metric in ("accuracy", "f1"):
        plt.figure(figsize=(8, 4))
        sns.lineplot(res, x="fold", y=metric, hue="model", marker="o")
        plt.tight_layout()
        plt.savefig(out / f"{metric}_by_fold.png", dpi=150)
        plt.close()
    pd.Series(rf.feature_importances_, FEATS).sort_values().plot.barh(title="Random Forest importance")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=150)


if __name__ == "__main__":
    main()
