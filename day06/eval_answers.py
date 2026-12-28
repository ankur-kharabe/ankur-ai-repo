"""Day 6: evaluate the whole copilot, not just retrieval. 16 labelled questions: 12 the binder answers,
4 it does not (the copilot must say "I can't find this").

Run from the course folder:
    python day06/eval_answers.py                      # real: fastembed + Groq (16 model calls at most)
    python day06/eval_answers.py --mock               # no network: hash embeddings + mock model
    python day06/eval_answers.py --chunker fixed      # Exercise 1: naive fixed-size chunks
    python day06/eval_answers.py --min-sim 0.65       # Exercise 2: another abstain threshold
Writes day06/answer_results.csv (one row per question) for your report.

What is measured, per question:
  retrieved_ok  an expected section is among the k chunks given to the model (retrieval did its job)
  correct       answerable: status answered, cites an expected section, contains every must_include
                unanswerable: status abstained_* (it said it can't find it)
  faithful      delivered answers passed faithfulness.check (by design every 'answered' row has)
The number that costs money: WRONG ANSWERS DELIVERED = answered but not correct. An abstention costs an
agent two minutes; a wrong amount costs a complaint, or a payout that should never have happened.
Gate (Project 1 rule): wrong answers delivered = 0, unanswerable abstained 4/4, answerable correct >= 10/12.
"""
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import answer as A  # noqa: E402  (answer.py handles --mock before importing llm)

QUESTIONS = HERE / "answer_questions.jsonl"

# Mock only: two planted model mistakes, so you can watch the checks work without a network.
#   A05: first answer invents "EUR 75"; faithfulness rejects it; the retry copies EUR 60 -> answered.
#   A07: both attempts cite an id that was never retrieved -> quarantined (a supervisor gets it).
PLANTED = {
    "A05": [json.dumps({"can_answer": True, "answer": "You can spend up to EUR 75 per day on essentials. [BW-5.3#1]",
                        "citations": ["BW-5.3#1"]})],
    "A07": [json.dumps({"can_answer": True, "answer": "You get 30 percent back. [BW-9.9#1]", "citations": ["BW-9.9#1"]})] * 2,
}


def load_questions(path=QUESTIONS):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def section_of(chunk_id, bot):
    c = bot.by_id.get(chunk_id)
    if c is None:
        return set()
    return set(c.get("sections") or [c["section"]])  # fixed chunks can span several sections


def score(q, r, bot):
    retrieved_sections = set().union(*(section_of(c, bot) for c in r["retrieved"])) if r["retrieved"] else set()
    cited_sections = set().union(*(section_of(c, bot) for c in r["citations"])) if r["citations"] else set()
    retrieved_ok = bool(set(q["sections"]) & retrieved_sections) if q["answerable"] else None
    if q["answerable"]:
        text = r["answer"].lower()
        correct = (r["status"] == "answered" and bool(set(q["sections"]) & cited_sections)
                   and all(m.lower() in text for m in q["must_include"]))
    else:
        correct = r["status"].startswith("abstained")
    return retrieved_ok, correct


def main():
    strategy = A.arg("--chunker", "section")
    bot = A.Copilot(strategy, k=A.arg("--k", 4, int), min_sim=A.arg("--min-sim", None, float))
    if A.llm.PROVIDER == "mock":
        for qid, answers in PLANTED.items():
            q = next(x for x in load_questions() if x["qid"] == qid)
            chunks, _ = bot.retrieve(q["question"])
            A.llm.MOCK_ANSWERS[f"eval:{qid}"] = list(answers) + [A.mock_answer(q["question"], chunks)]
    rows, start = [], time.perf_counter()
    for q in load_questions():
        r = bot.ask(q["question"], mock_key=f"eval:{q['qid']}")
        retrieved_ok, correct = score(q, r, bot)
        rows.append({"qid": q["qid"], "answerable": q["answerable"], "status": r["status"],
                     "correct": int(correct), "retrieved_ok": "" if retrieved_ok is None else int(retrieved_ok),
                     "top_sim": r["top_sim"], "attempts": r["attempts"], "tokens": r["tokens"],
                     "retrieved": " ".join(r["retrieved"]), "citations": " ".join(r["citations"]),
                     "answer": r["answer"], "problems": "; ".join(r["problems"])})
    seconds = time.perf_counter() - start

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    wrong_delivered = [r["qid"] for r in rows if r["status"] == "answered" and not r["correct"]]
    print(f"Embedder: {bot.searcher.embedder.name}   chunker: {strategy} ({len(bot.chunks)} chunks)   k={bot.k}"
          f"   gate min_sim={bot.min_sim:.2f}   {seconds:.1f} s")
    if bot.searcher.embedder.name == "hash-mock":
        print("MOCK: hash embeddings + a copy-a-sentence mock model. This tests the plumbing, NOT answer quality.")
    print(f"\n{'qid':4} {'status':20} {'ok':>2} {'retr':>4} {'sim':>6}  cites")
    for r in rows:
        print(f"{r['qid']:4} {r['status']:20} {r['correct']:>2} {str(r['retrieved_ok']):>4} {r['top_sim']:6.3f}  "
              f"{r['citations'] or '-'}")
    n_ok = sum(r["correct"] for r in ans)
    n_abst = sum(r["correct"] for r in una)
    print(f"\nAnswerable correct:        {n_ok}/{len(ans)}   (retrieval found the section: "
          f"{sum(r['retrieved_ok'] for r in ans)}/{len(ans)})")
    print(f"Unanswerable abstained:    {n_abst}/{len(una)}")
    print(f"False abstentions:         {sum(r['status'] != 'answered' for r in ans)}/{len(ans)}")
    print(f"Quarantined (unfaithful):  {sum(r['status'] == 'quarantined' for r in rows)}")
    print(f"WRONG ANSWERS DELIVERED:   {len(wrong_delivered)}   {', '.join(wrong_delivered) or ''}")
    sims_a = [r["top_sim"] for r in ans]
    sims_u = [r["top_sim"] for r in una]
    print(f"Top similarity: answerable {min(sims_a):.3f} to {max(sims_a):.3f}; "
          f"unanswerable {min(sims_u):.3f} to {max(sims_u):.3f}")
    ok = not wrong_delivered and n_abst == len(una) and n_ok >= 10
    print(f"\nGATE (0 wrong delivered, 4/4 abstained, >= 10/12 correct): {'PASS' if ok else 'FAIL'}")
    out = HERE / "answer_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Per-question results: {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
