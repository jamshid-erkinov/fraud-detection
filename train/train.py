"""Train the card fraud model on two days of real European card payments.

    python train/train.py          # download (150 MB), train, test, write model/

Data: Credit Card Fraud Detection, Machine Learning Group of ULB and Worldline, Open Database License (ODbL),
read from the copy on OpenML (data set 1597).
"""
import json
import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent
URL = "https://api.openml.org/data/v1/download/1673544/creditcard.arff"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "hour"]  # V1-V28: the bank's own numbers, names removed
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 200, "feature_fraction": 0.5,
          "lambda_l2": 10, "verbosity": -1, "num_threads": 4, "seed": 0, "deterministic": True}


def load():
    path = ROOT / "data" / "raw" / "creditcard.arff"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    with open(path) as file:
        names = []
        for line in file:
            if line.lower().startswith("@attribute"):
                names.append(line.split()[1].strip("'\""))
            if line.lower().startswith("@data"):
                break
        d = pd.read_csv(file, header=None, names=names, quotechar="'")
    d = d.drop_duplicates().sort_values("Time", kind="stable", ignore_index=True)
    d["Class"] = d.Class.astype(int)
    return d.assign(hour=d.Time % 86_400 / 3600)  # the recording starts at midnight


def split(d):
    """By time: the first 60% to learn, the next 20% to choose the alarm level, the last 20% to test."""
    a, b = d.Time.quantile([0.6, 0.8])
    return d[d.Time <= a], d[(d.Time > a) & (d.Time <= b)], d[d.Time > b]


def fit(train):
    return lgb.train(PARAMS, lgb.Dataset(train[FEATURES], train.Class), 400)


def alarm_level(real, risk):
    """The level with the best balance of caught frauds and false alarms (F1)."""
    precision, recall, level = precision_recall_curve(real, risk)
    return float(level[np.argmax(2 * precision * recall / np.maximum(precision + recall, 1e-9))])


def strangeness(train, test):
    """Isolation Forest: looks for unusual payments and never sees which ones were fraud."""
    forest = IsolationForest(n_estimators=200, max_samples=1024, random_state=0, n_jobs=4).fit(train[FEATURES])
    return -forest.score_samples(test[FEATURES])


def caught(real, risk, alarms):
    return int(real.to_numpy()[np.argsort(-risk)[:alarms]].sum())


def main():
    d = load()
    train, val, test = split(d)
    model = fit(train)
    level = alarm_level(val.Class, model.predict(val[FEATURES]))
    risk = model.predict(test[FEATURES])
    blocked, fraud = risk >= level, (test.Class == 1).to_numpy()
    strange = strangeness(train, test)
    alarms = int(blocked.sum())
    facts = {
        "test": len(test), "frauds": int(fraud.sum()), "alarms": alarms, "caught": int((blocked & fraud).sum()),
        "false": int((blocked & ~fraud).sum()), "missed": int((~blocked & fraud).sum()),
        "base_caught": caught(test.Class, strange, alarms), "base_caught_1000": caught(test.Class, strange, 1000),
        "amount_caught": caught(test.Class, test.Amount.to_numpy(), alarms),
        "ap": average_precision_score(fraud, risk) * 100, "base_ap": average_precision_score(fraud, strange) * 100,
        "money": float(test.Amount[blocked & fraud].sum()), "money_all": float(test.Amount[fraud].sum()),
        "rows": len(d), "all_frauds": int(d.Class.sum()), "train": len(train), "val": len(val)}
    print(json.dumps(facts, indent=1))

    # real test payments for the app: caught and missed frauds, false alarms and ordinary payments
    rng, shown = np.random.default_rng(4), []
    visible = (test.Amount >= 1).to_numpy()
    for kind, mask, n in (("caught", blocked & fraud, 24), ("missed", ~blocked & fraud, 6), ("false", blocked & ~fraud, 6), ("fine", ~blocked & ~fraud, 84)):
        shown += rng.choice(np.flatnonzero(mask & visible), min(n, (mask & visible).sum()), replace=False).tolist()
    payments = test.iloc[shown][FEATURES + ["Time", "Class"]].sort_values("Time")
    (ROOT / "model").mkdir(exist_ok=True)
    model.save_model(str(ROOT / "model" / "fraud.txt"))
    (ROOT / "model" / "report.json").write_text(json.dumps({"facts": facts, "level": level}, indent=1))
    (ROOT / "model" / "payments.json").write_text(json.dumps(
        {"features": FEATURES, "rows": payments[FEATURES].round(5).values.tolist(), "time": payments.Time.astype(int).tolist(),
         "fraud": payments.Class.tolist()}, separators=(",", ":")))


if __name__ == "__main__":
    main()
