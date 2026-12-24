"""Run with:  python -m pytest day04 -q   (no network needed: the provider is faked)"""
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
os.environ["LOG_QUIET"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import llm  # noqa: E402
import obs  # noqa: E402

llm.PROVIDER = "mock"
from day04 import service  # noqa: E402
import extractor  # noqa: E402

client = TestClient(service.app)
NOTES = extractor.read_notes(ROOT / "day02" / "notes_eval.txt")


# ---- A fake provider: raises the errors we tell it to, then answers --------------------------
class FakeAPIError(Exception):
    def __init__(self, status, retry_after=None):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.response = type("R", (), {"headers": {"retry-after": retry_after} if retry_after else {}})()


class Answer:
    def __init__(self, text="ok"):
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]
        self.usage = llm.Usage(10, 2)


@pytest.fixture
def provider(monkeypatch):
    """script = {model: [error or "ok", ...]}. Returns the list of (model) calls and the sleeps."""
    calls, sleeps, script = [], [], {}
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm, "_client", lambda: None)
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    monkeypatch.delenv("LLM_MODELS", raising=False)

    def fake_call(_client, kwargs):
        calls.append(kwargs["model"])
        step = script[kwargs["model"]].pop(0)
        if isinstance(step, Exception):
            raise step
        return Answer(f"answer from {kwargs['model']}")

    monkeypatch.setattr(llm, "_call", fake_call)
    return script, calls, sleeps


@pytest.fixture
def lines():
    got = []
    obs.SINKS.append(got.append)
    yield got
    obs.SINKS.remove(got.append)


# ---- llm.py retry policy -----------------------------------------------------------------------
def test_429_waits_and_retries_same_model(provider):
    script, calls, sleeps = provider
    script["openai/gpt-oss-20b"] = [FakeAPIError(429, retry_after="2"), "ok"]
    text, _, model = llm.chat([{"role": "user", "content": "hi"}])
    assert model == "openai/gpt-oss-20b" and calls == ["openai/gpt-oss-20b"] * 2
    assert sleeps == [2.0]  # honoured Retry-After


def test_404_skips_to_next_model_without_waiting(provider):
    script, calls, sleeps = provider
    script["openai/gpt-oss-20b"] = [FakeAPIError(404)]
    script["llama-3.3-70b-versatile"] = ["ok"]
    _, _, model = llm.chat([{"role": "user", "content": "hi"}])
    assert model == "llama-3.3-70b-versatile" and sleeps == []


def test_401_stops_at_once(provider):
    script, calls, _ = provider
    script["openai/gpt-oss-20b"] = [FakeAPIError(401)]
    with pytest.raises(SystemExit):
        llm.chat([{"role": "user", "content": "hi"}])
    assert calls == ["openai/gpt-oss-20b"]  # did not waste calls on other models


def test_daily_limit_is_not_waited_for(provider):
    script, calls, sleeps = provider
    script["openai/gpt-oss-20b"] = [FakeAPIError(429, retry_after="3600")]
    script["llama-3.3-70b-versatile"] = ["ok"]
    _, _, model = llm.chat([{"role": "user", "content": "hi"}])
    assert model == "llama-3.3-70b-versatile" and sleeps == []


def test_all_rate_limited_raises_with_every_model_named(provider):
    script, _, _ = provider
    for m in llm.MODELS["groq"]:
        script[m] = [FakeAPIError(429)] * llm.MAX_TRIES_PER_MODEL
    with pytest.raises(llm.RateLimited) as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert all(m in str(e.value) for m in llm.MODELS["groq"])


def test_mixed_failures_name_the_real_cause(provider):
    """Day 3's llm.py showed only the LAST error (a 404) and hid the 429 on the first model."""
    script, _, _ = provider
    script["openai/gpt-oss-20b"] = [FakeAPIError(429, retry_after="900")]
    script["llama-3.3-70b-versatile"] = [FakeAPIError(404)]
    script["llama-3.1-8b-instant"] = [FakeAPIError(404)]
    with pytest.raises(llm.ModelError) as e:
        llm.chat([{"role": "user", "content": "hi"}])
    assert "openai/gpt-oss-20b -> 429" in str(e.value) and "-> 404" in str(e.value)


def test_llm_models_override(monkeypatch):
    monkeypatch.setenv("LLM_MODELS", "llama-3.1-8b-instant, openai/gpt-oss-20b")
    assert llm.models() == ["llama-3.1-8b-instant", "openai/gpt-oss-20b"]


# ---- service: request id, logs, error codes ----------------------------------------------------
def test_request_id_is_kept_when_the_caller_sends_one():
    r = client.get("/health", headers={"X-Request-ID": "SNOW-INC0042"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "SNOW-INC0042"


def test_request_id_is_created_when_missing():
    r = client.get("/health")
    assert len(r.headers["X-Request-ID"]) == 12


def test_every_log_line_of_a_request_shares_its_id(lines):
    client.post("/extract", json={"note": NOTES[0]}, headers={"X-Request-ID": "req-one"})
    events = {l["event"] for l in lines if l["request_id"] == "req-one"}
    assert {"request_start", "llm_call", "extract_done", "request_end"} <= events


def test_batch_threads_keep_the_request_id(lines):
    client.post("/extract/batch", json={"notes": NOTES}, headers={"X-Request-ID": "req-batch"})
    done = [l for l in lines if l["event"] == "extract_done"]
    assert len(done) == 10 and all(l["request_id"] == "req-batch" for l in done)


def test_rate_limited_is_503_with_retry_after(monkeypatch):
    def busy(*args, **kwargs):
        raise llm.RateLimited("every model 429", retry_after=45)
    monkeypatch.setattr(llm, "chat", busy)
    r = client.post("/extract", json={"note": NOTES[1]})
    assert r.status_code == 503 and r.headers["Retry-After"] == "45"


def test_provider_down_is_502(monkeypatch):
    def broken(*args, **kwargs):
        raise llm.ModelError("every model failed")
    monkeypatch.setattr(llm, "chat", broken)
    r = client.post("/extract", json={"note": NOTES[1]})
    assert r.status_code == 502 and r.headers["X-Request-ID"]
