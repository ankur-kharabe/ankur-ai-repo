"""Day 4: which model names does YOUR key actually have? (diagnoses a 404 in 10 seconds)

Run from the course folder:
    python day04/list_models.py          # asks Groq for the live list (GET /models)
    python day04/list_models.py --mock   # no network: a canned list, to see the output format
Prints every chat model your key can use, then checks each name in llm.MODELS (or LLM_MODELS).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if "--mock" in sys.argv:
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ.setdefault("LOG_QUIET", "1")

import llm  # noqa: E402

# Mock only: an example of what the live list can look like. NOT the real list: run without --mock.
MOCK_IDS = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
            "whisper-large-v3"]


def live_ids():
    if llm.PROVIDER == "mock":
        return MOCK_IDS
    return sorted(m.id for m in llm._client().models.list().data)


def main():
    ids = live_ids()
    print(f"{len(ids)} models available to this key ({llm.PROVIDER}):")
    for i in ids:
        print("   ", i)
    wanted = llm.models() if (llm.PROVIDER != "mock" or os.getenv("LLM_MODELS")) else llm.MODELS["groq"]
    print("\nYour fallback list:")
    missing = 0
    for name in wanted:
        ok = name in ids
        missing += not ok
        print(f"  {'OK     ' if ok else 'MISSING'}  {name}" + ("" if ok else "   <- a call to this name returns 404"))
    if missing:
        good = [n for n in wanted if n in ids]
        print(f"\nFix: export LLM_MODELS={','.join(good) or 'a-name-from-the-list-above'}"
              "   (or edit MODELS in llm.py and commit it)")
    else:
        print("\nAll names are live. A 404 now would mean a typo in LLM_MODELS.")


if __name__ == "__main__":
    main()
