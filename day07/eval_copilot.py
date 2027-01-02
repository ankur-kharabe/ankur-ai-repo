"""Day 7: the Day 6 eval (16 questions) on copilot v2, so you can see what prompt v2 and the judge change.

Run from the course folder:
    python day07/eval_copilot.py                          # prompt v2 + judge (real)
    python day07/eval_copilot.py --prompt v1 --no-judge   # = your Day 6 run (baseline)
    python day07/eval_copilot.py --prompt v2 --no-judge   # Exercise 1: the prompt change alone
    python day07/eval_copilot.py --mock                   # no network
Writes day07/copilot_results.csv.

A held answer counts as an abstention: the agent sees "can't find" (correct for U01-U04, a false
abstention for A01-A12). Same gate as Day 6: 0 wrong delivered, 4/4 abstained, >= 10/12 correct.
New columns: what the judge held, and what the judge COSTS (tokens and time per question).
"""
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import copilot as C  # noqa: E402  (copilot.py handles --mock)
import eval_answers as E  # noqa: E402  (Day 6: load_questions, score)

A = C.A


def main():
    prompt = A.arg("--prompt", "v2")
    use_judge = "--no-judge" not in sys.argv
    bot = C.Copilot2(k=A.arg("--k", 4, int), min_sim=A.arg("--min-sim", None, float), prompt=prompt,
                     use_judge=use_judge)
    rows, start = [], time.perf_counter()
    for q in E.load_questions():
        r = bot.ask(q["question"], mock_key=f"eval2:{prompt}:{q['qid']}")
        retrieved_ok, correct = E.score(q, {**r, "status": "abstained_judge" if r["status"].startswith("held")
                                            else r["status"]}, bot)
        j = r["judge"] or {}
        rows.append({"qid": q["qid"], "answerable": q["answerable"], "status": r["status"], "correct": int(correct),
                     "top_sim": r["top_sim"], "tokens": r["tokens"], "judge_tokens": r["judge_tokens"],
                     "latency_ms": r["latency_ms"], "citations": " ".join(r["citations"]), "answer": r["answer"],
                     "held_answer": r.get("held_answer", ""), "judge_reason": j.get("reason", ""),
                     "unsupported": " | ".join(j.get("unsupported", []))})
    seconds = time.perf_counter() - start

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    wrong = [r["qid"] for r in rows if r["status"] == "answered" and not r["correct"]]
    held = [r["qid"] for r in rows if r["status"].startswith("held")]
    print(f"Embedder: {bot.searcher.embedder.name}   prompt {prompt}   judge "
          f"{', '.join(C.J.judge_models()) if use_judge else 'OFF'}   gate min_sim={bot.min_sim:.2f}   {seconds:.1f} s")
    if bot.searcher.embedder.name == "hash-mock":
        print("MOCK: hash embeddings, copy-a-sentence model, word-overlap judge. Plumbing only.")
    print(f"\n{'qid':4} {'status':19} {'ok':>2} {'sim':>6} {'tok':>5} {'judge':>5}  cites")
    for r in rows:
        print(f"{r['qid']:4} {r['status']:19} {r['correct']:>2} {r['top_sim']:6.3f} {r['tokens']:5} "
              f"{r['judge_tokens']:5}  {r['citations'] or '-'}")
    n_ok, n_abst = sum(r["correct"] for r in ans), sum(r["correct"] for r in una)
    print(f"\nAnswerable correct:        {n_ok}/{len(ans)}")
    print(f"Unanswerable abstained:    {n_abst}/{len(una)}")
    print(f"False abstentions:         {sum(r['status'] != 'answered' for r in ans)}/{len(ans)}")
    print(f"Held by the judge:         {len(held)}   {', '.join(held)}")
    print(f"WRONG ANSWERS DELIVERED:   {len(wrong)}   {', '.join(wrong)}")
    tok = sum(r["tokens"] for r in rows)
    jtok = sum(r["judge_tokens"] for r in rows)
    print(f"Tokens: answers {tok}, judge {jtok} (+{round(100 * jtok / tok) if tok else 0}%)   "
          f"mean latency {sum(r['latency_ms'] for r in rows) // len(rows)} ms per question")
    ok = not wrong and n_abst == len(una) and n_ok >= 10
    print(f"\nGATE (0 wrong delivered, 4/4 abstained, >= 10/12 correct): {'PASS' if ok else 'FAIL'}")
    out = HERE / "copilot_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Per-question results: {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
