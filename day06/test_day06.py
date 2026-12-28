"""Run with:  python -m pytest day06 -q   (no network, no model download: hash embeddings + mock model)"""
import json
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBED_PROVIDER"] = "hash"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402

import answer as A  # noqa: E402
import chunking as C  # noqa: E402
import faithfulness as F  # noqa: E402

A.llm.PROVIDER = "mock"


# ---- chunking ------------------------------------------------------------------------------------
def test_binder_has_20_sections_and_a_version():
    md = C.read_binder()
    assert len(C.parse_sections(md)) == 20
    assert C.binder_version(md) == "2026.4"


def test_section_chunks_have_citable_unique_ids():
    cs = C.chunk_by_section(C.read_binder())
    ids = [c["id"] for c in cs]
    assert len(ids) == len(set(ids)) == 20
    assert ids[0] == "BW-1.1#1" and cs[0]["title"] == "Delays > 1.1 When a delay becomes a compensation case"


def test_long_sections_split_on_sentences_with_overlap():
    cs = C.chunk_by_section(C.read_binder(), max_words=60, overlap=15)
    parts = [c for c in cs if c["section"] == "1.2"]
    assert len(parts) >= 2 and parts[1]["id"] == "BW-1.2#2"
    assert parts[1]["text"].split()[:15] == parts[0]["text"].split()[-15:]  # the overlap is carried
    assert parts[0]["text"].endswith(".")  # cut at a sentence end, never mid-sentence


def test_sentence_split_keeps_amounts_whole():
    s = C.split_sentences("Up to 1,500 km: EUR 250. Inside the EU: EUR 400. Done.")
    assert s == ["Up to 1,500 km: EUR 250.", "Inside the EU: EUR 400.", "Done."]


def test_fixed_chunks_ignore_headings_and_record_every_section_they_touch():
    cs = C.chunk_fixed(C.read_binder(), size=80)
    assert all(len(c["text"].split()) <= 80 for c in cs)
    assert any(len(c["sections"]) > 1 for c in cs)  # a fixed cut mixes rules: the core problem


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        C.chunk_by_section(C.read_binder(), max_words=20, overlap=20)


# ---- faithfulness ----------------------------------------------------------------------------------
GIVEN = {"BW-3.2#1": "At Vilnius, agents issue a meal voucher of EUR 12 per passenger once a departure delay "
                     "reaches 2 hours, and a second voucher of EUR 12 after 5 hours.",
         "BW-1.2#1": "Up to 1,500 km: EUR 250. Inside the EU and longer than 1,500 km: EUR 400."}


def test_numbers_are_normalised():
    assert F.numbers_in("EUR 1,500. And 2 hours, 50 percent.") == {"1500", "2", "50"}


def test_faithful_answer_passes():
    a = {"can_answer": True, "answer": "The voucher is EUR 12 after 2 hours [BW-3.2#1].", "citations": ["BW-3.2#1"]}
    assert F.check(a, GIVEN) == []


def test_invented_number_fails():
    a = {"can_answer": True, "answer": "The voucher is EUR 15 [BW-3.2#1].", "citations": ["BW-3.2#1"]}
    assert F.check(a, GIVEN) == ["numbers not in the cited sources: 15"]


def test_number_must_be_in_the_CITED_chunk_not_just_any_chunk():
    a = {"can_answer": True, "answer": "You get EUR 400 [BW-3.2#1].", "citations": ["BW-3.2#1"]}
    assert F.check(a, GIVEN) == ["numbers not in the cited sources: 400"]


def test_unknown_citation_and_missing_citation_fail():
    assert "cites ids that were not in the sources: BW-9.9#1" in F.check(
        {"can_answer": True, "answer": "Yes.", "citations": ["BW-9.9#1"]}, GIVEN)
    assert F.check({"can_answer": True, "answer": "Yes.", "citations": []}, GIVEN)[0].startswith("no citation")


def test_abstention_makes_no_claims():
    assert F.check({"can_answer": False, "answer": A.CANT_FIND, "citations": []}, GIVEN) == []


# ---- the copilot pipeline (mock model) -------------------------------------------------------------
@pytest.fixture(scope="module")
def bot():
    return A.Copilot("section", k=4)


def say(**answer):
    return json.dumps(answer)


def test_low_similarity_abstains_without_calling_the_model(bot, monkeypatch):
    called = []
    monkeypatch.setattr(A.llm, "chat", lambda *a, **k: called.append(1))
    strict = A.Copilot("section", k=4, min_sim=0.99)
    r = strict.ask("How much is the meal voucher at Vilnius?")
    assert r["status"] == "abstained_retrieval" and called == [] and r["tokens"] == 0


def test_good_answer_is_delivered_with_its_citation(bot):
    A.llm.MOCK_ANSWERS["t1"] = [say(can_answer=True, answer="EUR 12 after 2 hours [BW-3.2#1].", citations=["BW-3.2#1"])]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="t1")
    assert r["status"] == "answered" and r["citations"] == ["BW-3.2#1"] and r["attempts"] == 1


def test_invented_amount_is_retried_then_fixed(bot):
    A.llm.MOCK_ANSWERS["t2"] = [say(can_answer=True, answer="EUR 20 [BW-3.2#1].", citations=["BW-3.2#1"]),
                                say(can_answer=True, answer="EUR 12 [BW-3.2#1].", citations=["BW-3.2#1"])]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="t2")
    assert r["status"] == "answered" and r["attempts"] == 2 and "12" in r["answer"]


def test_unfaithful_twice_is_quarantined_and_never_shown(bot):
    bad = say(can_answer=True, answer="EUR 20 [BW-3.2#1].", citations=["BW-3.2#1"])
    A.llm.MOCK_ANSWERS["t3"] = [bad, bad]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="t3")
    assert r["status"] == "quarantined" and r["answer"] == A.CANT_FIND and "20" in r["problems"][0]


def test_broken_json_is_retried(bot):
    A.llm.MOCK_ANSWERS["t4"] = ["Sure! The voucher is EUR 12.",
                                say(can_answer=True, answer="EUR 12 [BW-3.2#1].", citations=["BW-3.2#1"])]
    r = bot.ask("How much is the meal voucher at Vilnius?", mock_key="t4")
    assert r["status"] == "answered" and r["attempts"] == 2


def test_model_can_abstain(bot):
    A.llm.MOCK_ANSWERS["t5"] = [say(can_answer=False, answer=A.CANT_FIND, citations=[])]
    r = bot.ask("Can I take my cat in the cabin to Oslo?", mock_key="t5")
    assert r["status"] in ("abstained_model", "abstained_retrieval")


def test_prompt_carries_ids_version_and_the_rules(bot):
    chunks, _ = bot.retrieve("meal voucher at Vilnius")
    msgs = A.build_messages("meal voucher at Vilnius", chunks, bot.version)
    assert "[BW-3.2#1]" in msgs[1]["content"] and "version 2026.4" in msgs[1]["content"]
    assert "ONLY" in msgs[0]["content"] and "can_answer false" in msgs[0]["content"]
