"""Card fraud: API and page.   uvicorn backend.app:app

The bank removed the names of its 28 numbers, so nobody can type in a payment of their own.
The page shows real payments from the test period instead.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
# "async def" everywhere: requests run one after another, so a model is never loaded twice at the same time
app = FastAPI(title="Card fraud")


@lru_cache(maxsize=1)
def report_data():
    return json.loads((ROOT / "model" / "report.json").read_text())


@lru_cache(maxsize=1)
def payments():
    return json.loads((ROOT / "model" / "payments.json").read_text())


@lru_cache(maxsize=1)
def model():
    import lightgbm as lgb
    return lgb.Booster(model_file=str(ROOT / "model" / "fraud.txt"))


@app.get("/api/report")
async def report():
    return report_data()


@app.get("/api/payments")
async def feed(page: int = 0):
    """Seven payments: three suspicious ones and four ordinary ones. `open` is the one the page checks first."""
    p, level = payments(), report_data()["level"]
    risk = model().predict(np.array(p["rows"]), num_threads=1)
    hard = [i for i, r in enumerate(risk) if r >= level or p["fraud"][i]]
    easy = [i for i, r in enumerate(risk) if r < level and not p["fraud"][i]]
    rng = np.random.default_rng(page % 1000)
    pick = sorted([*rng.choice(hard, 3, replace=False), *rng.choice(easy, 4, replace=False)], key=lambda i: -p["time"][i])
    amount, hour = p["features"].index("Amount"), p["features"].index("hour")
    first = int(rng.choice([i for i in pick if risk[i] >= level] or pick))
    return {"open": first, "payments": [{"id": int(i), "amount": p["rows"][i][amount], "hour": p["rows"][i][hour]} for i in pick]}


@app.get("/api/check/{payment}")
async def check(payment: int):
    p = payments()
    if not 0 <= payment < len(p["rows"]):
        raise HTTPException(404, "no_such_payment")
    risk = float(model().predict(np.array([p["rows"][payment]]), num_threads=1)[0])
    return {"risk": risk, "blocked": risk >= report_data()["level"], "fraud": bool(p["fraud"][payment])}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
