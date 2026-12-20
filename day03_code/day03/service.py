"""Day 3 build: the incident extractor as a web service (FastAPI).

Run from the course folder (in the Codespace terminal):
    uvicorn day03.service:app --reload                       # real model (Groq)
    LLM_PROVIDER=mock uvicorn day03.service:app --reload     # no network: canned answers
Then open the PORTS tab, click the globe on port 8000 and add /docs to the address.

The service is a thin layer: the contract and the retry logic stay in day02/extractor.py.
Think of it as the serving layer on top of your silver table: same rules, now callable by other systems.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal, Optional

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "day02"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from day02 import eval_extractor
import llm  # noqa: E402
from day02 import extractor  # noqa: E402

if llm.PROVIDER == "mock":
    from day02 import eval_extractor  # noqa: E402,F401  (loads the canned answers for INC-001..010)

VERSION = "0.3.0"
MAX_BATCH = 20
WORKERS = int(os.getenv("EXTRACT_WORKERS", "4"))

app = FastAPI(title="Baggage incident extractor", version=VERSION,
              description="Turns one free-text incident note into a validated row. Fictional data only.")


# ---- The API contract: what callers send and what they get back -------------------------------
class ExtractRequest(BaseModel):
    note: str = Field(min_length=15, max_length=4000, pattern=r"^ID: INC-\d{3}",
                      description="Raw note. First line must be 'ID: INC-123'.")
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")


class ExtractResponse(BaseModel):
    status: Literal["ok", "quarantined"]
    incident: Optional[extractor.Incident] = None
    problem: Optional[str] = None
    attempts: int
    model: str
    tokens: int
    latency_ms: int


class BatchRequest(BaseModel):
    notes: List[str] = Field(min_length=1, max_length=MAX_BATCH)
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")


class BatchResponse(BaseModel):
    results: List[ExtractResponse]
    ok: int
    quarantined: int
    needs_human: int
    seconds: float


# ---- Logic -------------------------------------------------------------------------------------
def run_one(note: str, version: str) -> ExtractResponse:
    try:
        r = extractor.extract(note, version)
    except ValueError as e:  # unknown prompt version
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # the model provider is down, rate-limited or the key is wrong
        raise HTTPException(status_code=502, detail=f"model provider failed: {type(e).__name__}")
    return ExtractResponse(
        status="ok" if r["row"] else "quarantined",
        incident=r["row"],
        problem=r["problem"],
        attempts=r["attempts"],
        model=r["model"],
        tokens=r["prompt_tokens"] + r["completion_tokens"],
        latency_ms=round(r["seconds"] * 1000),
    )


# ---- Endpoints ---------------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION, "provider": llm.PROVIDER, "workers": WORKERS}


@app.post("/extract", response_model=ExtractResponse)
def extract_one(req: ExtractRequest):
    return run_one(req.note, req.prompt_version)


@app.post("/extract/batch", response_model=BatchResponse)
def extract_batch(req: BatchRequest):
    bad = [i for i, n in enumerate(req.notes) if not n.startswith("ID: INC-")]
    if bad:
        raise HTTPException(status_code=422, detail=f"notes at positions {bad} do not start with 'ID: INC-'")
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:  # several calls in flight at once
        results = list(pool.map(lambda n: run_one(n, req.prompt_version), req.notes))
    return BatchResponse(
        results=results,
        ok=sum(r.status == "ok" for r in results),
        quarantined=sum(r.status == "quarantined" for r in results),
        needs_human=sum(1 for r in results if r.incident and r.incident.needs_human),
        seconds=round(time.perf_counter() - start, 2),
    )
