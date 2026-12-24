"""Day 4 build: the Day 3 service, made operable. Version 0.4.0.

New since Day 3:
  1. Request ID: every response carries an X-Request-ID header. If the caller sends one (ServiceNow can),
     we keep it; otherwise we create one. Every log line written while serving that request carries it,
     including lines written inside the worker threads of /extract/batch.
  2. Structured access log: one JSON line when a request starts and one when it ends (status, latency).
  3. Honest errors for callers: rate-limited -> 503 + Retry-After ("try again in N seconds"),
     provider broken -> 502, our bug -> 500. Each tells the caller something different to do.

Run from the course folder (Codespace terminal):
    uvicorn day04.service:app --reload                       # real model (Groq)
    LLM_PROVIDER=mock uvicorn day04.service:app --reload     # no network: canned answers
"""
import contextvars
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "day02"))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import llm  # noqa: E402
import day02.extractor  # noqa: E402
from obs import log, request_id  # noqa: E402

if llm.PROVIDER == "mock":
    import day02.eval_extractor  # noqa: E402,F401  (loads the canned answers for INC-001..010)

VERSION = "0.4.0"
MAX_BATCH = 20
WORKERS = int(os.getenv("EXTRACT_WORKERS", "4"))

app = FastAPI(title="Baggage incident extractor", version=VERSION,
              description="Turns one free-text incident note into a validated row. Fictional data only.")


# ---- 1. Request ID + access log: runs around EVERY request ---------------------------------------
@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = request_id.set(rid)  # from here on, every log() in this request carries rid
    start = time.perf_counter()
    log("request_start", method=request.method, path=request.url.path)
    try:
        response = await call_next(request)
    except Exception as e:  # a bug in our code: log it with the id, answer 500 (never a stack trace)
        log("request_crash", error=type(e).__name__)
        response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    response.headers["X-Request-ID"] = rid
    log("request_end", path=request.url.path, status=response.status_code,
        latency_ms=round((time.perf_counter() - start) * 1000))
    request_id.reset(token)
    return response


# ---- The API contract (unchanged from Day 3) ---------------------------------------------------
class ExtractRequest(BaseModel):
    note: str = Field(min_length=15, max_length=4000, pattern=r"^ID: INC-\d{3}",
                      description="Raw note. First line must be 'ID: INC-123'.")
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")


class ExtractResponse(BaseModel):
    status: Literal["ok", "quarantined"]
    incident: Optional[day02.extractor.Incident] = None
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


# ---- 3. Logic with honest error codes ----------------------------------------------------------
def run_one(note: str, version: str) -> ExtractResponse:
    incident_id = day02.extractor.note_id(note)
    try:
        r = day02.extractor.extract(note, version)
    except ValueError as e:  # unknown prompt version: the caller's mistake
        raise HTTPException(status_code=400, detail=str(e))
    except llm.RateLimited as e:  # busy, not broken: tell the caller WHEN to come back
        wait = int(e.retry_after or 30)
        log("extract_rate_limited", incident_id=incident_id, retry_after=wait)
        raise HTTPException(status_code=503, detail="model provider is rate-limiting us; retry later",
                            headers={"Retry-After": str(wait)})
    except Exception as e:  # provider down, unknown models, wrong key
        log("extract_provider_failed", incident_id=incident_id, error=type(e).__name__)
        raise HTTPException(status_code=502, detail=f"model provider failed: {type(e).__name__}")
    row = r["row"]
    log("extract_done", incident_id=incident_id, status="ok" if row else "quarantined",
        attempts=r["attempts"], model=r["model"], needs_human=bool(row and row.needs_human))
    return ExtractResponse(
        status="ok" if row else "quarantined",
        incident=row,
        problem=r["problem"],
        attempts=r["attempts"],
        model=r["model"],
        tokens=r["prompt_tokens"] + r["completion_tokens"],
        latency_ms=round(r["seconds"] * 1000),
    )


# ---- Endpoints ---------------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": VERSION, "provider": llm.PROVIDER, "workers": WORKERS,
            "models": llm.models()}


@app.post("/extract", response_model=ExtractResponse)
def extract_one(req: ExtractRequest):
    return run_one(req.note, req.prompt_version)


@app.post("/extract/batch", response_model=BatchResponse)
def extract_batch(req: BatchRequest):
    bad = [i for i, n in enumerate(req.notes) if not n.startswith("ID: INC-")]
    if bad:
        raise HTTPException(status_code=422, detail=f"notes at positions {bad} do not start with 'ID: INC-'")
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        # 2. Worker threads do NOT inherit the request's context: without copy_context() their log
        #    lines would say request_id "-". One fresh copy per task (a copy can't be shared by threads).
        futures = [pool.submit(contextvars.copy_context().run, run_one, n, req.prompt_version) for n in req.notes]
        results = [f.result() for f in futures]
    return BatchResponse(
        results=results,
        ok=sum(r.status == "ok" for r in results),
        quarantined=sum(r.status == "quarantined" for r in results),
        needs_human=sum(1 for r in results if r.incident and r.incident.needs_human),
        seconds=round(time.perf_counter() - start, 2),
    )
