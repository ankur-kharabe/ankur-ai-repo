"""Day 2 build: measure the extractor on a labelled (gold) set, per field, with cost and latency.

Run from the course folder:
    python day02/eval_extractor.py --mock              # no network: canned answers, tests the plumbing
    python day02/eval_extractor.py --prompt v1         # real model, prompt v1
    python day02/eval_extractor.py --prompt v2         # real model, prompt v2
    python day02/eval_extractor.py --prompt both       # both, plus a side-by-side table
Writes day02/eval_<version>_errors.csv (every wrong field, for review).
"""
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOCK = "--mock" in sys.argv
if MOCK:
    os.environ["LLM_PROVIDER"] = "mock"

sys.path.insert(0, str(HERE))
import extractor  # noqa: E402
import llm  # noqa: E402

if MOCK:
    llm.PROVIDER = "mock"

FIELDS = ["country", "category", "bag_count", "flight", "severity", "needs_human"]

# Release gate, like a data-quality threshold that blocks a deploy.
GATE = {"overall": 0.95, "high_recall": 1.0}

# USD per 1 million tokens (input, output). Groq list prices seen in late 2026:
# check console.groq.com/docs/models before you quote them. On the free tier you pay nothing.
PRICES = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "mock-model": (0.075, 0.30),  # priced like gpt-oss-20b so mock numbers look realistic
}


def load_gold(path=HERE / "gold.jsonl"):
    return {r["incident_id"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines()) if r}


def field_ok(predicted, expected):
    """A list in the gold file means 'any of these answers is acceptable'."""
    if isinstance(expected, list):
        return predicted in expected
    return predicted == expected


def score(results, gold):
    """results: {incident_id: extract() result}. Returns a metrics dict and a list of errors."""
    per_field = {f: 0 for f in FIELDS}
    errors = []
    for incident_id, expected in gold.items():
        row = results[incident_id]["row"]
        for f in FIELDS:
            got = getattr(row, f) if row else "QUARANTINED"
            if field_ok(got, expected[f]):
                per_field[f] += 1
            else:
                errors.append({"incident_id": incident_id, "field": f, "expected": expected[f], "got": got})
    n = len(gold)
    gold_high = [i for i, g in gold.items() if g["severity"] == "high"]
    pred_high = [i for i, r in results.items() if r["row"] and r["row"].severity == "high"]
    caught = len(set(gold_high) & set(pred_high))
    return {
        "notes": n,
        "per_field": {f: per_field[f] / n for f in FIELDS},
        "overall": sum(per_field.values()) / (n * len(FIELDS)),
        "correct": sum(per_field.values()),
        "total": n * len(FIELDS),
        "high_recall": caught / len(gold_high) if gold_high else 1.0,
        "high_precision": caught / len(pred_high) if pred_high else 1.0,
        "quarantined": sum(1 for r in results.values() if r["row"] is None),
        "retried": sum(1 for r in results.values() if r["attempts"] > 1),
    }, errors


def cost_and_latency(results):
    usd = 0.0
    for r in results.values():
        price_in, price_out = PRICES.get(r["model"], (0.0, 0.0))
        usd += r["prompt_tokens"] / 1e6 * price_in + r["completion_tokens"] / 1e6 * price_out
    n = len(results)
    secs = sorted(r["seconds"] for r in results.values())
    return {
        "tokens_per_note": sum(r["prompt_tokens"] + r["completion_tokens"] for r in results.values()) / n,
        "usd_per_1000": usd / n * 1000,
        "mean_seconds": sum(secs) / n,
        "max_seconds": secs[-1],
    }


def run(version):
    notes = extractor.read_notes(HERE / "notes_eval.txt")
    gold = load_gold()
    results = {}
    for note in notes:
        results[extractor.note_id(note)] = extractor.extract(note, version)
    metrics, errors = score(results, gold)
    money = cost_and_latency(results)

    with (HERE / f"eval_{version}_errors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["incident_id", "field", "expected", "got"])
        w.writeheader()
        w.writerows(errors)

    print(f"=== Prompt {version} on {metrics['notes']} labelled notes ===")
    for field, acc in metrics["per_field"].items():
        bar = "#" * round(acc * 20)
        print(f"  {field:<12} {acc:6.0%}  {bar}")
    print(f"  OVERALL      {metrics['overall']:6.1%}  ({metrics['correct']}/{metrics['total']} fields)")
    print(f"  High severity caught (recall): {metrics['high_recall']:.0%}   "
          f"Flagged high that were high (precision): {metrics['high_precision']:.0%}")
    print(f"  Retried: {metrics['retried']}   Quarantined: {metrics['quarantined']}")
    print(f"  Tokens per note: {money['tokens_per_note']:.0f}   Cost per 1,000 notes: ${money['usd_per_1000']:.3f}")
    if MOCK:
        print("  Latency: not meaningful in --mock (no network)")
    else:
        print(f"  Latency per note: mean {money['mean_seconds']:.2f}s, max {money['max_seconds']:.2f}s")
    if errors:
        print("  Wrong fields:")
        for e in errors:
            print(f"    {e['incident_id']}  {e['field']:<12} expected {e['expected']!r:<8} got {e['got']!r}")
    passed = metrics["overall"] >= GATE["overall"] and metrics["high_recall"] >= GATE["high_recall"]
    print(f"  GATE (overall >= {GATE['overall']:.0%} and every high case caught): {'PASS' if passed else 'FAIL'}")
    print()
    return metrics, money


def main():
    choice = "both"
    if "--prompt" in sys.argv:
        choice = sys.argv[sys.argv.index("--prompt") + 1]
    versions = ["v1", "v2"] if choice == "both" else [choice]
    summary = {v: run(v) for v in versions}
    if len(versions) == 2:
        (m1, c1), (m2, c2) = summary["v1"], summary["v2"]
        print("=== v1 vs v2 ===")
        print(f"  Overall accuracy     {m1['overall']:6.1%}  ->  {m2['overall']:6.1%}")
        print(f"  High precision       {m1['high_precision']:6.0%}  ->  {m2['high_precision']:6.0%}")
        print(f"  Tokens per note      {c1['tokens_per_note']:6.0f}  ->  {c2['tokens_per_note']:6.0f}")
        print(f"  Cost per 1,000 notes ${c1['usd_per_1000']:.3f}  ->  ${c2['usd_per_1000']:.3f}")


# ---- Canned answers for --mock and the tests --------------------------------------------------
def _row(i, city, cc, cat, count, flight, sev, human, summary):
    return json.dumps(dict(incident_id=i, airport_city=city, country=cc, category=cat, bag_count=count,
                           flight=flight, severity=sev, needs_human=human, summary_en=summary))


_GOOD = {
    "INC-001": _row("INC-001", "Vilnius", "LT", "delayed", 2, "BT341", "low", False, "Two bags missed the BT341 connection and are being rebooked."),
    "INC-002": _row("INC-002", "Frankfurt", "DE", "damaged", 1, "LH1287", "medium", True, "One LH1287 suitcase was damaged; the passenger wants compensation."),
    "INC-003": _row("INC-003", "Amsterdam", "NL", "delayed", 3, "KL1771", "medium", False, "Three KL1771 bags are stuck because the line 7 scanner is down."),
    "INC-004": _row("INC-004", "Dublin", "IE", "security", 1, None, "high", True, "An unattended bag closed gate B12; police are on site."),
    "INC-005": _row("INC-005", "Lisbon", "PT", "lost", 1, "TP1351", "high", True, "A TP1351 suitcase never arrived; third complaint on this route today."),
    "INC-006": _row("INC-006", "Vilnius", "LT", "misrouted", None, "FR2911", "high", True, "A repeated tag reader fault sent an unknown number of bags to the wrong chute."),
    "INC-007": _row("INC-007", "Madrid", "ES", "damaged", 2, "IB3166", "medium", True, "Two IB3166 bags arrived wet; the passenger asks for compensation."),
    "INC-008": _row("INC-008", "Paris", "FR", "lost", 1, "AF1146", "medium", False, "A suitcase from AF1146 never arrived; last scanned in Warsaw."),
    "INC-009": _row("INC-009", "Milan", "IT", "delayed", 40, "AZ2011", "medium", False, "A 20-minute stop on belt 3 delayed 40 AZ2011 bags."),
    "INC-010": _row("INC-010", "Vienna", "AT", "security", 1, "OS111", "high", True, "A suspicious bag at check-in 4 cleared the area; police informed."),
}
_V1_MISTAKES = {  # realistic errors for the Day 1 prompt
    "INC-006": [_GOOD["INC-006"].replace('"bag_count": null', '"bag_count": 0'), _GOOD["INC-006"]],  # fixed on retry
    "INC-007": [_GOOD["INC-007"].replace('"needs_human": true', '"needs_human": false')],  # missed Spanish compensation
    "INC-008": [_GOOD["INC-008"].replace('"medium"', '"high"').replace('"needs_human": false', '"needs_human": true')],
    "INC-009": [_GOOD["INC-009"].replace('"medium"', '"high"').replace('"needs_human": false', '"needs_human": true')],
}
_V2_MISTAKES = {
    "INC-008": [_GOOD["INC-008"].replace('"needs_human": false', '"needs_human": true')],  # still over-cautious here
}
for _id, _good in _GOOD.items():
    llm.MOCK_ANSWERS[f"v1:{_id}"] = list(_V1_MISTAKES.get(_id, [_good]))
    llm.MOCK_ANSWERS[f"v2:{_id}"] = list(_V2_MISTAKES.get(_id, [_good]))

if __name__ == "__main__":
    main()
