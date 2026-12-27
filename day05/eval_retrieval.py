"""Day 5: measure retrieval BEFORE any model writes an answer. A RAG answer can only be as good as
the passages it is given, so this is the first quality gate of Project 1.

Run from the course folder:
    python day05/eval_retrieval.py            # real embeddings (fastembed, first run downloads ~70 MB)
    python day05/eval_retrieval.py --mock     # hash mock: tests the plumbing, NOT semantic quality
Writes day05/retrieval_results.csv (one row per question and method) for your report.

Metrics (16 labelled questions in questions.jsonl):
    hit@1, hit@3   share of questions with a relevant passage in the top 1 / top 3
    MRR            mean of 1 / position of the first relevant passage
Gate (Project 1 rule): hybrid hit@3 >= 0.90, and no "exact" question missed by hybrid.
"""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieval as R  # noqa: E402

HERE = Path(__file__).resolve().parent
MODES = ("bm25", "vector", "hybrid")
GATE_HIT3 = 0.90


def evaluate(searcher, questions):
    rows = []
    for q in questions:
        for mode in MODES:
            ranking = searcher.search(q["question"], mode, k=len(searcher.ids))
            rows.append({
                "qid": q["qid"], "kind": q["kind"], "mode": mode,
                "top3": " ".join(ranking[:3]), "relevant": " ".join(q["relevant"]),
                "hit1": R.hit_at_k(ranking, q["relevant"], 1),
                "hit3": R.hit_at_k(ranking, q["relevant"], 3),
                "rr": round(R.reciprocal_rank(ranking, q["relevant"]), 3),
            })
    return rows


def summary(rows):
    out = {}
    for mode in MODES:
        mine = [r for r in rows if r["mode"] == mode]
        n = len(mine)
        out[mode] = {
            "hit1": sum(r["hit1"] for r in mine) / n,
            "hit3": sum(r["hit3"] for r in mine) / n,
            "mrr": sum(r["rr"] for r in mine) / n,
            "missed": [r["qid"] for r in mine if not r["hit3"]],
        }
    return out


def gate(rows, s):
    exact_missed = [r["qid"] for r in rows if r["mode"] == "hybrid" and r["kind"] == "exact" and not r["hit3"]]
    ok = s["hybrid"]["hit3"] >= GATE_HIT3 and not exact_missed
    return ok, exact_missed


def main():
    start = time.perf_counter()
    searcher = R.Searcher()
    built = time.perf_counter() - start
    questions = R.load_questions()
    rows = evaluate(searcher, questions)
    s = summary(rows)
    print(f"Embedder: {searcher.embedder.name}   passages: {len(searcher.ids)}   questions: {len(questions)}"
          f"   index built in {built:.1f} s")
    if searcher.embedder.name == "hash-mock":
        print("MOCK EMBEDDER: the vector and hybrid numbers below do NOT measure semantic search.")
    print(f"\n{'method':8} {'hit@1':>6} {'hit@3':>6} {'MRR':>6}   missed at 3")
    for mode in MODES:
        m = s[mode]
        print(f"{mode:8} {m['hit1']:6.2f} {m['hit3']:6.2f} {m['mrr']:6.2f}   {', '.join(m['missed']) or '-'}")
    ok, exact_missed = gate(rows, s)
    print(f"\nGATE (hybrid hit@3 >= {GATE_HIT3:.2f}, no exact-code question missed): "
          + ("PASS" if ok else "FAIL" + (f"  exact missed: {', '.join(exact_missed)}" if exact_missed else "")))
    out = HERE / "retrieval_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Per-question results: {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
