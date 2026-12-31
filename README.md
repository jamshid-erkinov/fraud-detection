# Is this payment a fraud?

A list of real card payments. Tap one: would the model block it, and was that right?

<img src="docs/screenshot.jpg" width="360" alt="The app on a phone">

| Tested on 56,744 later payments, 74 of them fraud | Frauds caught with 63 alarms |
|---|---|
| Block the largest amounts | 0 |
| Isolation Forest (no labels) | 1 |
| LightGBM | **56** (only 7 false alarms, 18 frauds missed) |

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To train again, run the tests or open the notebook:

```bash
pip install -r requirements-train.txt
python train/train.py            # downloads the data into data/raw
pytest
```

Training downloads 150 MB and takes about a minute.

## Data

Credit Card Fraud Detection, Machine Learning Group of ULB and Worldline, Open Database License (ODbL):
https://www.openml.org/d/1597. 283,726 payments with European cards over two days in September 2013.
The bank replaced its 28 measurements with nameless numbers, so a visitor cannot type in a payment.

## Limits

Two days, 74 frauds in the test period. Real systems must be retrained all the time.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/fraud-detection
