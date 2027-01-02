"""Day 7 build: Project 1 as a service. POST /ask -> a grounded answer, its citations and the binder version.

Same operating rules as your Day 4 extractor service (request id on every response and log line,
503 + Retry-After when the provider is busy, 502 when it is broken), now in front of the copilot.
The index (chunks + vectors) is built ONCE at startup, like warming a cache, not on every request.

Run from the course folder (Codespace terminal):
    uvicorn day07.service:app --reload                                  # real: fastembed + Groq + judge
    LLM_PROVIDER=mock EMBED_PROVIDER=hash uvicorn day07.service:app --reload   # no network
Then, in a second terminal:
    curl -s localhost:8000/health
    curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \\
         -d '{"question": "How much is the meal voucher at Vilnius?"}'
Or open http://localhost:8000/docs (Codespaces: the PORTS tab, port 8000) and try it in the browser.
"""
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "day05", ROOT / "day06", HERE):
    sys.path.insert(0, str(p))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import copilot as C  # noqa: E402
from obs import log, request_id  # noqa: E402

llm = C.llm
VERSION = "0.7.0"

app = FastAPI(title="BalticWings regulation copilot", version=VERSION,
              description="Answers agents' questions ONLY from the Passenger Care Binder, with citations. "
                          "Fictional airline, practice data, not legal advice.")


@lru_cache(maxsize=4)
def get_bot(prompt="v2", use_judge=True):
    """One copilot per (prompt, judge) setting, built on first use and then reused (the index is the slow part)."""
    return C.Copilot2(prompt=prompt, use_judge=use_judge)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = request_id.set(rid)
    start = time.perf_counter()
    log("request_start", method=request.method, path=request.url.path)
    try:
        response = await call_next(request)
    except Exception as e:
        log("request_crash", error=type(e).__name__)
        response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    response.headers["X-Request-ID"] = rid
    log("request_end", path=request.url.path, status=response.status_code,
        latency_ms=round((time.perf_counter() - start) * 1000))
    request_id.reset(token)
    return response


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500, description="The agent's question, any language.")
    prompt_version: Literal["v1", "v2"] = "v2"
    judge: bool = True


class JudgeInfo(BaseModel):
    verdict: Literal["pass", "fail", "error"]
    model: Optional[str]
    reason: str


class AskResponse(BaseModel):
    status: Literal["answered", "abstained_retrieval", "abstained_model", "quarantined",
                    "held_by_judge", "held_judge_error"]
    answer: str
    citations: List[str]
    binder_version: str
    top_sim: float
    judge: Optional[JudgeInfo] = None
    needs_supervisor: bool
    latency_ms: int


@app.get("/health")
def health():
    bot = get_bot()
    return {"status": "ok", "version": VERSION, "provider": llm.PROVIDER, "binder_version": bot.version,
            "chunks": len(bot.chunks), "embedder": bot.searcher.embedder.name, "min_sim": bot.min_sim,
            "answer_models": llm.models(), "judge_models": C.J.judge_models()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    bot = get_bot(req.prompt_version, req.judge)
    try:
        r = bot.ask(req.question)
    except llm.RateLimited as e:
        wait = int(e.retry_after or 30)
        raise HTTPException(status_code=503, detail="model provider is rate-limiting us; retry later",
                            headers={"Retry-After": str(wait)})
    except llm.ModelError as e:
        raise HTTPException(status_code=502, detail=f"model provider failed: {type(e).__name__}")
    j = r["judge"]
    return AskResponse(
        status=r["status"], answer=r["answer"], citations=r["citations"], binder_version=r["binder_version"],
        top_sim=r["top_sim"], latency_ms=r["latency_ms"],
        judge=JudgeInfo(verdict=j["verdict"], model=j["model"], reason=j["reason"]) if j else None,
        needs_supervisor=r["status"] != "answered",
    )
