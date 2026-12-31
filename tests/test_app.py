import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app import app, payments  # noqa: E402

client = TestClient(app)


def test_pages():
    assert client.get("/").status_code == 200
    f = client.get("/api/report").json()["facts"]
    assert f["caught"] > 10 * max(f["base_caught"], 1) and f["false"] < f["caught"] / 4
    assert f["caught"] + f["false"] == f["alarms"] and f["caught"] + f["missed"] == f["frauds"]


def test_feed():
    for page in range(20):
        feed = client.get("/api/payments", params={"page": page}).json()
        ids = {p["id"] for p in feed["payments"]}
        assert len(ids) == 7 and feed["open"] in ids and all(set(p) == {"id", "amount", "hour"} for p in feed["payments"])


def test_check():
    answers = [client.get(f"/api/check/{i}").json() for i in range(len(payments()["rows"]))]
    kinds = {(a["blocked"], a["fraud"]) for a in answers}
    assert kinds == {(True, True), (True, False), (False, True), (False, False)}  # right answers and both kinds of mistakes
    assert all(0 <= a["risk"] <= 1 for a in answers)


def test_bad_input():
    assert client.get("/api/check/99999").status_code == 404 and client.get("/api/check/abc").status_code == 422
    assert client.get("/api/payments", params={"page": -5}).status_code == 200
