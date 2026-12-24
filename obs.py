"""Day 4: observability in one small module. Every log line is one JSON object, and every line
written while a request is being served carries that request's id.

Think of it as the audit columns on a Delta table (run_id, ingested_at): without them you can
see that something went wrong, but not which request, which model call or which retry it was.

    from obs import log, request_id
    request_id.set("a1b2c3")            # the service does this once per request
    log("llm_call", model="openai/gpt-oss-20b", latency_ms=812)
    -> {"ts": "2026-12-21T09:14:03.120Z", "event": "llm_call", "request_id": "a1b2c3", "model": ..., ...}

Lines go to the terminal (stderr) and to logs/app.jsonl (one JSON per line, easy to load with pandas).
Never log a key, a full note or a passenger name: log ids, counts, timings and error types.
"""
import contextvars
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_FILE = Path(os.getenv("LOG_FILE", str(ROOT / "logs" / "app.jsonl")))
QUIET = os.getenv("LOG_QUIET", "0") == "1"  # tests set this so the terminal stays readable

# A ContextVar is a variable with one value per request (per task), not one per program.
# Two requests served at the same time each see their own id.
request_id = contextvars.ContextVar("request_id", default="-")

_lock = threading.Lock()
SINKS = []  # extra destinations (tests append a list's .append here)


def log(event, **fields):
    """Write one structured line. Returns the dict, which makes testing easy."""
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "event": event, "request_id": request_id.get()}
    line.update(fields)
    text = json.dumps(line, default=str)
    with _lock:  # several threads may log at once; keep each line whole
        if not QUIET:
            print(text, file=sys.stderr)
        try:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass  # logging must never break the service
        for sink in SINKS:
            sink(line)
    return line
