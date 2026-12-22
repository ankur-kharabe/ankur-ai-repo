"""Day 3 repair: is one eval run enough? Run the same eval several times and look at the spread.

Run from the course folder:
    python day03/eval_runs.py --prompt v2 --runs 3        # real model
    python day03/eval_runs.py --prompt v2 --runs 3 --mock # no network: replays your own Day 2 results
Prints overall accuracy per run, mean, min and max, and which fields changed between runs.
"""
import contextlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "day02"))
MOCK = "--mock" in sys.argv
if MOCK:
    os.environ["LLM_PROVIDER"] = "mock"

from day02 import eval_extractor as ev  # noqa: E402
import llm  # noqa: E402

if MOCK:
    llm.PROVIDER = "mock"


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# Mock only: three runs of prompt v2 that copy what you saw on Day 2 (same prompt, temperature 0).
def _with(incident_id, **changes):
    row = json.loads(ev._GOOD[incident_id])
    row.update(changes)
    return json.dumps(row)


MOCK_RUNS = [
    {"INC-003": _with("INC-003", category="lost"),  # your eval_v2_errors.csv
     "INC-004": _with("INC-004", bag_count=None), "INC-008": _with("INC-008", bag_count=None),
     "INC-010": _with("INC-010", bag_count=None)},
    {"INC-004": _with("INC-004", bag_count=None)},  # your committed eval_v3_errors.csv
    {"INC-003": _with("INC-003", category="lost"),  # the v3 run in your report
     "INC-004": _with("INC-004", bag_count=None), "INC-005": _with("INC-005", bag_count=None),
     "INC-008": _with("INC-008", bag_count=None), "INC-010": _with("INC-010", bag_count=None)},
]


def load_mock_run(version, i):
    for incident_id, good in ev._GOOD.items():
        llm.MOCK_ANSWERS[f"{version}:{incident_id}"] = [MOCK_RUNS[i % len(MOCK_RUNS)].get(incident_id, good)]


def one_run(version):
    """Runs the Day 2 eval quietly and returns (overall accuracy, set of wrong (id, field) pairs)."""
    with contextlib.redirect_stdout(io.StringIO()):
        metrics, _money = ev.run(version)
    with (ev.HERE / f"eval_{version}_errors.csv").open(encoding="utf-8") as f:
        wrong = {tuple(line.split(",")[:2]) for line in f.read().splitlines()[1:] if line}
    return metrics["overall"], wrong


def main():
    version, runs = arg("--prompt", "v2"), int(arg("--runs", "3"))
    scores, wrong_counts = [], Counter()
    for i in range(runs):
        if MOCK:
            load_mock_run(version, i)
        overall, wrong = one_run(version)
        scores.append(overall)
        wrong_counts.update(wrong)
        print(f"run {i + 1}: {overall:6.1%}   wrong: {', '.join(f'{a} {b}' for a, b in sorted(wrong)) or 'none'}")
    mean = sum(scores) / len(scores)
    print(f"\nprompt {version}, {runs} runs: mean {mean:.1%}  min {min(scores):.1%}  max {max(scores):.1%}"
          f"  spread {max(scores) - min(scores):.1%}")
    always = sorted(k for k, n in wrong_counts.items() if n == runs)
    flaky = sorted(k for k, n in wrong_counts.items() if n < runs)
    print("always wrong (a real problem):  ", ", ".join(f"{a} {b}" for a, b in always) or "none")
    print("sometimes wrong (unstable):     ", ", ".join(f"{a} {b}" for a, b in flaky) or "none")
    gate = min(scores) >= ev.GATE["overall"]
    print(f"GATE on the WORST run (>= {ev.GATE['overall']:.0%}): {'PASS' if gate else 'FAIL'}")


if __name__ == "__main__":
    main()
