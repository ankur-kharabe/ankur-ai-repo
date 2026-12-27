"""Day 5: pytest loads this file first, before any test module.

Problem it fixes: the Day 4 tests use a FAKE provider (instant answers, fake 401/404/429 errors) and
obs.py wrote those lines into the real logs/app.jsonl. That is why read_logs.py showed
llama-3.3-70b-versatile with p50 = 0 ms and 401/404/429 errors you never really got.
Test data in a production table is the same bug as test rows landing in a gold Delta table.

Fix: every pytest run logs to its own throw-away file. The service and scripts still use logs/app.jsonl.
"""
import os
import tempfile

os.environ["LOG_FILE"] = os.path.join(tempfile.mkdtemp(prefix="pytest-logs-"), "app.jsonl")
os.environ.setdefault("LOG_QUIET", "1")
