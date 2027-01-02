"""Run with:  python -m pytest day07 -q   (no network, no model download: hash embeddings + mock models)"""
import json
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBED_PROVIDER"] = "hash"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "day05", ROOT / "day06", HERE):
    sys.path.insert(0, str(p))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import llm  # noqa: E402

llm.PROVIDER = "mock"
import judge as J  # noqa: E402
import copilot as C  # noqa: E402
import eval_judge as EJ  # noqa: E402
from day07 import service  # noqa: E402

VOUCHER = {"BW-3.2#1": "At Vilnius, agents issue a meal voucher of EUR 12 per passenger once a departure delay "
                       "reaches 2 hours, and a second voucher of EUR 12 after 5 hours."}


def verdict(ok=True, answers=True, claims=None):
    claims = claims or [{"claim": "EUR 12 after 2 hours", "supported": ok, "source": "BW-3.2#1"}]
    return json.dumps({"claims": claims, "answers_question": answers,
                       "verdict": "pass" if ok and answers else "fail", "reason": "test"})


# ---- llm.py v5 --------------------------------------------------------------------------------------
def test_model_list_is_used_for_one_call_only(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm, "_client", lambda: None)
    monkeypatch.delenv("LLM_MODELS", raising=False)

    class Ok:
        choices = [type("C", (), {"message": type("M", (), {"content": "{}"})()})()]
        usage = llm.Usage(1, 1)

    monkeypatch.setattr(llm, "_call", lambda _c, kw: seen.append(kw["model"]) or Ok())
    llm.chat([{"role": "user", "content": "x"}], model_list=["llama-3.3-70b-versatile"])
    llm.chat([{"role": "user", "content": "x"}])
    assert seen == ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"]


# ---- judge: contract and fail-closed ------------------------------------------------------------------
def test_judge_pass():
    llm.MOCK_ANSWERS["j1"] = [verdict(True)]
    v = J.judge("voucher?", "EUR 12 after 2 hours [BW-3.2#1]", VOUCHER, mock_key="j1")
    assert v["verdict"] == "pass" and v["unsupported"] == []


def test_judge_fail_lists_the_unsupported_claim():
    claims = [{"claim": "EUR 12 after 2 hours", "supported": True, "source": "BW-3.2#1"},
              {"claim": "paid in cash", "supported": False, "source": None}]
    llm.MOCK_ANSWERS["j2"] = [verdict(False, claims=claims)]
    v = J.judge("voucher?", "...", VOUCHER, mock_key="j2")
    assert v["verdict"] == "fail" and v["unsupported"] == ["paid in cash"]


def test_off_topic_answer_fails_even_if_every_claim_is_true():
    llm.MOCK_ANSWERS["j3"] = [verdict(True, answers=False)]
    v = J.judge("voucher?", "...", VOUCHER, mock_key="j3")
    assert v["verdict"] == "fail" and "(does not answer the question)" in v["unsupported"]


def test_verdict_that_contradicts_its_claims_is_rejected():
    bad = json.dumps({"claims": [{"claim": "x", "supported": False, "source": None}],
                      "answers_question": True, "verdict": "pass", "reason": "looks fine"})
    assert J.parse_verdict(bad)[0] is None


def test_junk_twice_fails_closed():
    llm.MOCK_ANSWERS["j4"] = ["Looks good to me!", "Still not JSON"]
    v = J.judge("voucher?", "...", VOUCHER, mock_key="j4")
    assert v["verdict"] == "error" and v["attempts"] == 2


def test_junk_then_valid_is_retried():
    llm.MOCK_ANSWERS["j5"] = ["{}", verdict(True)]
    v = J.judge("voucher?", "...", VOUCHER, mock_key="j5")
    assert v["verdict"] == "pass" and v["attempts"] == 2


def test_judge_provider_down_fails_closed(monkeypatch):
    def down(*a, **k):
        raise llm.ModelError("every model failed")
    monkeypatch.setattr(llm, "chat", down)
    assert J.judge("voucher?", "...", VOUCHER)["verdict"] == "error"


def test_judge_runs_on_the_judge_models(monkeypatch):
    got = {}

    def spy(messages, **kw):
        got.update(kw)
        return verdict(True), llm.Usage(1, 1), "x"
    monkeypatch.setattr(llm, "chat", spy)
    monkeypatch.setenv("JUDGE_MODELS", "llama-3.3-70b-versatile, openai/gpt-oss-20b")
    J.judge("voucher?", "...", VOUCHER)
    assert got["model_list"] == ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"] and got["temperature"] == 0


def test_judge_sees_question_answer_and_only_cited_sources():
    msgs = J.build_judge_messages("voucher?", "EUR 12 [BW-3.2#1]", VOUCHER)
    assert "voucher?" in msgs[1]["content"] and "[BW-3.2#1]" in msgs[1]["content"]
    assert "do not use your own knowledge" in msgs[0]["content"]


# ---- the judge's own test set ----------------------------------------------------------------------------
def test_judge_cases_are_labelled_and_cite_real_chunks():
    cases = EJ.load_cases()
    ids = {c["id"] for c in C.A.chunking.make_chunks("section")}
    assert len(cases) == 16 and {c["label"] for c in cases} == {"pass", "fail"}
    assert sum(c["label"] == "fail" for c in cases) == 9
    assert all(set(c["citations"]) <= ids for c in cases)


def test_number_check_alone_misses_most_bad_answers():
    rows = EJ.run()
    assert EJ.confusion(rows, "rules")["caught"] == 1  # only J13 (EUR 50) has a wrong number


# ---- copilot v2 ----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def bot():
    return C.Copilot2(prompt="v2", use_judge=True)


def good_answer():
    return json.dumps({"can_answer": True, "answer": "EUR 12 after 2 hours [BW-3.2#1].", "citations": ["BW-3.2#1"]})


def test_prompt_v2_adds_rule_7_and_v1_is_day6():
    assert "7. If the sources contain the rule but the answer DEPENDS" in C.PROMPTS["v2"]
    assert C.PROMPTS["v1"] == C.A.SYSTEM and "7." not in C.PROMPTS["v1"]
    with pytest.raises(ValueError):
        C.Copilot2(prompt="v9")


def test_judge_pass_delivers_the_answer(bot):
    llm.MOCK_ANSWERS["c1"], llm.MOCK_ANSWERS["c1j"] = [good_answer()], [verdict(True)]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="c1", judge_key="c1j")
    assert r["status"] == "answered" and r["citations"] == ["BW-3.2#1"] and r["binder_version"] == "2026.4"


def test_judge_fail_holds_the_answer_for_a_supervisor(bot):
    llm.MOCK_ANSWERS["c2"], llm.MOCK_ANSWERS["c2j"] = [good_answer()], [verdict(False)]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="c2", judge_key="c2j")
    assert r["status"] == "held_by_judge" and r["answer"] == C.CANT_FIND
    assert r["held_answer"].startswith("EUR 12") and r["citations"] == []


def test_judge_error_holds_too(bot):
    llm.MOCK_ANSWERS["c3"], llm.MOCK_ANSWERS["c3j"] = [good_answer()], ["junk", "junk"]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="c3", judge_key="c3j")
    assert r["status"] == "held_judge_error" and r["answer"] == C.CANT_FIND


def test_judge_is_skipped_when_the_number_check_already_failed(bot, monkeypatch):
    called = []
    monkeypatch.setattr(J, "judge", lambda *a, **k: called.append(1))
    bad = json.dumps({"can_answer": True, "answer": "EUR 20 [BW-3.2#1].", "citations": ["BW-3.2#1"]})
    llm.MOCK_ANSWERS["c4"] = [bad, bad]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="c4")
    assert r["status"] == "quarantined" and called == []  # don't pay for a judge on a rejected answer


# ---- service -----------------------------------------------------------------------------------------
client = TestClient(service.app)


def test_health_shows_binder_and_models():
    r = client.get("/health")
    body = r.json()
    assert r.status_code == 200 and body["binder_version"] == "2026.4" and body["chunks"] == 20
    assert body["judge_models"] and r.headers["X-Request-ID"]


def test_ask_returns_answer_with_citations_and_request_id():
    r = client.post("/ask", json={"question": "How much is the meal voucher at Vilnius?"},
                    headers={"X-Request-ID": "agent-desk-7"})
    body = r.json()
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "agent-desk-7"
    assert body["binder_version"] == "2026.4" and body["status"] in ("answered", "held_by_judge")
    assert body["needs_supervisor"] == (body["status"] != "answered")


def test_ask_rejects_bad_requests_before_any_model_call():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "voucher at VNO?", "prompt_version": "v9"}).status_code == 422


def test_ask_rate_limited_is_503_with_retry_after(monkeypatch):
    def busy(*a, **k):
        raise llm.RateLimited("429 everywhere", retry_after=40)
    monkeypatch.setattr(llm, "chat", busy)
    r = client.post("/ask", json={"question": "How much is the meal voucher at Vilnius?"})
    assert r.status_code == 503 and r.headers["Retry-After"] == "40"
