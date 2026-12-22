"""Run with:  python -m pytest day03 -q   (no network needed: the model is mocked)"""
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import llm  # noqa: E402

llm.PROVIDER = "mock"
from day03_code.day03 import service  # noqa: E402
from day02 import extractor  # noqa: E402

client = TestClient(service.app)
NOTES = extractor.read_notes(ROOT / "day02" / "notes_eval.txt")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["provider"] == "mock"


def test_extract_one_ok():
    r = client.post("/extract", json={"note": NOTES[0]})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok"
    assert body["incident"]["country"] == "LT" and body["incident"]["severity"] == "low"


def test_bad_input_is_422_before_any_model_call():
    r = client.post("/extract", json={"note": "bag lost somewhere, please help"})
    assert r.status_code == 422


def test_unknown_prompt_version_is_400():
    r = client.post("/extract", json={"note": NOTES[0], "prompt_version": "v9"})
    assert r.status_code == 400


def test_quarantine_is_a_normal_answer_not_a_crash():
    bad = '{"incident_id":"INC-099","airport_city":"Riga","country":"Latvia","category":"lost","bag_count":1,' \
          '"flight":null,"severity":"medium","needs_human":false,"summary_en":"x"}'
    llm.MOCK_ANSWERS["v2:INC-099"] = [bad, bad]
    r = client.post("/extract", json={"note": "ID: INC-099\nFrom: Desk, Riga (LV)\nOne bag lost."})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "quarantined"
    assert body["attempts"] == 2 and "country" in body["problem"]


def test_batch_of_ten():
    r = client.post("/extract/batch", json={"notes": NOTES})
    body = r.json()
    assert r.status_code == 200 and body["ok"] + body["quarantined"] == 10
    assert len(body["results"]) == 10


def test_batch_rejects_bad_note_with_its_position():
    r = client.post("/extract/batch", json={"notes": [NOTES[0], "hello world, no id here"]})
    assert r.status_code == 422 and "[1]" in r.json()["detail"]


def test_provider_down_is_502(monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("Groq unreachable")
    monkeypatch.setattr(llm, "chat", broken)
    r = client.post("/extract", json={"note": NOTES[1]})
    assert r.status_code == 502
