"""Day 4: logs are a table. Load logs/app.jsonl with pandas and answer ops questions.

Run from the course folder:
    python day04/read_logs.py                 # summary of everything in logs/app.jsonl
    python day04/read_logs.py --id req-42     # the full story of one request, in order
Like querying a bronze audit table: group, count, percentiles.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "app.jsonl"


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    if not LOG.exists():
        print("No logs yet: start the service and send a few requests first.")
        return
    df = pd.read_json(LOG, lines=True, dtype=False)
    rid = arg("--id")
    if rid:
        story = df[df["request_id"] == rid]
        cols = [c for c in ["ts", "event", "path", "model", "attempt", "status", "incident_id", "latency_ms"] if c in story]
        view = story[cols].map(lambda v: "" if pd.isna(v) else int(v) if isinstance(v, float) and v.is_integer() else v)
        print(view.to_string(index=False) if len(story) else f"no lines for request_id {rid}")
        return

    ends = df[df["event"] == "request_end"]
    print(f"Requests: {len(ends)}   by status: {ends['status'].value_counts().sort_index().to_dict()}")
    calls = df[df["event"] == "llm_call"]
    if len(calls):
        stats = calls.groupby("model")["latency_ms"].describe(percentiles=[0.5, 0.95])[["count", "50%", "95%"]]
        print("\nModel calls (latency in ms):")
        print(stats.rename(columns={"50%": "p50", "95%": "p95"}).round(0).to_string())
    errors = df[df["event"] == "llm_error"]
    if len(errors):
        print("\nModel errors by model and status:")
        print(errors.groupby(["model", "status"], dropna=False).size().to_string())
    slow = ends.sort_values("latency_ms", ascending=False).head(3)
    print("\nSlowest requests (look one up with --id):")
    print(slow[["request_id", "path", "status", "latency_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
