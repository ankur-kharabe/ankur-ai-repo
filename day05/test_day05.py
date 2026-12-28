"""Run with:  python -m pytest day05 -q   (no network, no model download: uses the hash mock)"""
import math
import os
import sys
from pathlib import Path

os.environ["EMBED_PROVIDER"] = "hash"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

import retrieval as R  # noqa: E402


def test_handbook_splits_into_19_passages_with_unique_ids():
    ps = R.load_passages()
    ids = [p["id"] for p in ps]
    assert len(ps) == 19 and len(set(ids)) == 19
    assert ids[0] == "P01" and ids[-1] == "S03"
    assert all(p["text"] for p in ps)  # no empty passage


def test_every_question_points_at_real_passages():
    ids = {p["id"] for p in R.load_passages()}
    qs = R.load_questions()
    assert len(qs) == 17
    assert all(set(q["relevant"]) <= ids and q["kind"] in ("exact", "paraphrase") for q in qs)


def test_tokenize_keeps_codes_whole_and_drops_stop_words():
    assert R.tokenize("What does SOP-BG-07 say at the VNO desk?") == ["sop-bg-07", "say", "vno", "desk"]


def test_bm25_rare_word_beats_common_word():
    docs = ["delay delay delay passenger", "passenger voucher", "passenger hotel"]
    s = R.BM25(docs).scores("voucher")
    assert s[1] > 0 and s[0] == 0 and s[2] == 0


def test_bm25_term_frequency_saturates():
    one = R.BM25(["fee x x x x", "fee fee x x x", "y y y y y"]).scores("fee")
    assert one[1] > one[0]                      # two mentions beat one...
    assert one[1] < 2 * one[0]                  # ...but are worth less than double (k1 saturation)


def test_bm25_known_value():
    # 3 docs, 'b' appears in 1 doc: idf = ln((3 - 1 + 0.5) / (1 + 0.5) + 1) = ln(8/3)
    s = R.BM25(["a b", "a c", "a d"]).scores("b")
    assert s[0] == pytest.approx(math.log(8 / 3), rel=1e-6)  # equal length docs: tf part = 1


def test_cosine():
    assert R.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert R.cosine([1, 0], [0, 3]) == pytest.approx(0.0)
    assert R.cosine([1, 1], [2, 2]) == pytest.approx(1.0)   # length does not matter, direction does
    assert R.cosine([0, 0], [1, 1]) == 0.0                   # no crash on an empty vector


def test_rrf_rewards_agreement():
    fused = R.rrf([["A", "B", "C"], ["B", "C", "A"]], k=60)
    assert fused[0] == "B"                      # 2nd + 1st beats 1st + 3rd
    assert R.rrf([["A"], []]) == ["A"]          # an empty list (no keyword match) is fine


def test_bm25_ranking_leaves_out_passages_without_any_query_word():
    s = R.Searcher()
    assert s.bm25_ranking("SOP-BG-07") == ["S02"]


def test_exact_code_found_by_bm25_and_hybrid():
    s = R.Searcher()
    assert s.search("SOP-BG-07", "bm25", 1) == ["S02"]
    assert s.search("SOP-BG-07", "hybrid", 1) == ["S02"]


def test_metrics():
    assert R.hit_at_k(["P03", "P02", "P01"], ["P01"], 3) == 1
    assert R.hit_at_k(["P03", "P02", "P01"], ["P01"], 2) == 0
    assert R.reciprocal_rank(["P03", "P02", "P01"], ["P02", "P01"]) == pytest.approx(0.5)
    assert R.reciprocal_rank(["P03"], ["P09"]) == 0.0


def test_unknown_mode_is_a_clear_error():
    with pytest.raises(ValueError, match="unknown mode"):
        R.Searcher().search("x", "magic")


def test_vector_cache_is_keyed_on_text(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "CACHE", tmp_path)
    e = R.HashEmbedder()
    R.cached_passage_vectors(e, ["one", "two"])
    R.cached_passage_vectors(e, ["one", "two"])
    R.cached_passage_vectors(e, ["one", "CHANGED"])
    assert len(list(tmp_path.glob("*.npy"))) == 2   # same text reuses the file, new text makes a new one
