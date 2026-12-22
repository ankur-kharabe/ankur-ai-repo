"""Day 3: call your running service like another system would (ServiceNow, an ops app, a pipeline).

Start the service first (terminal 1):  uvicorn day03.service:app --reload
Then in terminal 2:                    python day03/call_batch.py
Options: --url http://localhost:8000   --prompt v2
"""
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from day02.extractor import read_notes  # noqa: E402


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    url = arg("--url", "http://localhost:8000").rstrip("/")
    notes = read_notes(ROOT / "day02" / "notes_eval.txt")
    health = requests.get(f"{url}/health", timeout=5).json()
    print(f"service {health['version']}  provider={health['provider']}  workers={health['workers']}")
    r = requests.post(f"{url}/extract/batch", json={"notes": notes, "prompt_version": arg("--prompt", "v2")}, timeout=120)
    if r.status_code != 200:
        print("HTTP", r.status_code, r.text[:300])
        return
    body = r.json()
    for res in body["results"]:
        row = res["incident"]
        if row:
            print(f"{res['status']:<11} {row['incident_id']}  {row['category']:<9} sev={row['severity']:<6} "
                  f"human={row['needs_human']!s:<5} {res['latency_ms']:>5} ms")
        else:
            print(f"{res['status']:<11} {res['problem']}")
    print(f"\nok={body['ok']} quarantined={body['quarantined']} needs_human={body['needs_human']} "
          f"wall time={body['seconds']}s for {len(notes)} notes")


if __name__ == "__main__":
    main()
