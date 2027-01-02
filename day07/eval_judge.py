"""Day 7: test the judge BEFORE you trust it. 16 labelled answers: 7 good, 9 bad (invented promises,
reversed rules, an off-topic answer...). Both checks run on every case:
  rules   day06/faithfulness.py (numbers + citation ids): cheap, exact, blind to meaning
  judge   day07/judge.py (a second model reads the claims): reads meaning, costs a call, can be wrong

Run from the course folder:
    python day07/eval_judge.py            # real judge (JUDGE_MODELS, default llama-3.3-70b first)
    python day07/eval_judge.py --mock     # word-overlap mock judge: plumbing only
    JUDGE_MODELS=openai/gpt-oss-20b python day07/eval_judge.py     # Exercise 2: the same model as the answerer
Writes day07/judge_results.csv.

The numbers that matter (it is a confusion matrix, same as Day 5's precision/recall):
  caught        bad answers the check failed       (recall on bad answers: a miss reaches the agent)
  false alarms  good answers the check failed      (cost: a supervisor reads a fine answer)
  errors        judge gave no usable verdict       (fail closed: counted as a FAIL, so as a hold)
Gate for using the judge in the copilot: rules + judge catch 9/9 and false alarms <= 1/7.
"""
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "day06"))

import judge as J  # noqa: E402  (judge.py handles --mock before importing llm)
import chunking  # noqa: E402
import faithfulness  # noqa: E402

CASES = HERE / "judge_cases.jsonl"


def load_cases(path=CASES):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def run(cases=None):
    by_id = {c["id"]: c["text"] for c in chunking.make_chunks("section")}
    rows = []
    for case in cases or load_cases():
        sources = {cid: by_id[cid] for cid in case["citations"]}
        answer = {"can_answer": True, "answer": case["answer"], "citations": case["citations"]}
        rules = "fail" if faithfulness.check(answer, sources) else "pass"
        v = J.judge(case["question"], case["answer"], sources, mock_key=f"judgecase:{case['case']}")
        judge_says = "fail" if v["verdict"] in ("fail", "error") else "pass"  # error = fail closed
        both = "fail" if "fail" in (rules, judge_says) else "pass"
        rows.append({"case": case["case"], "label": case["label"], "rules": rules, "judge": v["verdict"],
                     "combined": both, "model": v["model"], "tokens": v["tokens"],
                     "unsupported": " | ".join(v["unsupported"]), "reason": v["reason"]})
    return rows


def confusion(rows, col):
    bad = [r for r in rows if r["label"] == "fail"]
    good = [r for r in rows if r["label"] == "pass"]
    said_fail = lambda r: r[col] in ("fail", "error")  # noqa: E731
    return {"caught": sum(map(said_fail, bad)), "bad": len(bad),
            "false_alarms": sum(map(said_fail, good)), "good": len(good),
            "missed": [r["case"] for r in bad if not said_fail(r)],
            "alarms": [r["case"] for r in good if said_fail(r)]}


def main():
    start = time.perf_counter()
    rows = run()
    seconds = time.perf_counter() - start
    print(f"Judge models: {', '.join(J.judge_models())}   provider: {J.llm.PROVIDER}   {seconds:.1f} s")
    if J.llm.PROVIDER == "mock":
        print("MOCK: a word-overlap heuristic stands in for the judge. It tests the plumbing, NOT judging.")
    print(f"\n{'case':5} {'label':5} {'rules':5} {'judge':6} {'both':5}  unsupported claim (judge)")
    for r in rows:
        print(f"{r['case']:5} {r['label']:5} {r['rules']:5} {r['judge']:6} {r['combined']:5}  {r['unsupported'][:70]}")
    print()
    for col, name in (("rules", "Rules only (faithfulness.py)"), ("judge", "Judge only"), ("combined", "Rules + judge")):
        c = confusion(rows, col)
        print(f"{name:30} caught {c['caught']}/{c['bad']}   false alarms {c['false_alarms']}/{c['good']}"
              f"   missed: {', '.join(c['missed']) or '-'}   alarms: {', '.join(c['alarms']) or '-'}")
    errors = sum(r["judge"] == "error" for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    print(f"Judge errors (fail closed): {errors}   judge tokens: {tokens} ({tokens // max(len(rows), 1)} per answer)")
    c = confusion(rows, "combined")
    ok = c["caught"] == c["bad"] and c["false_alarms"] <= 1
    print(f"\nGATE (rules + judge catch {c['bad']}/{c['bad']}, false alarms <= 1): {'PASS' if ok else 'FAIL'}")
    out = HERE / "judge_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Per-case results: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
