"""One place for model settings. Every script in the course imports from here.

Providers (set LLM_PROVIDER in .env or as an environment variable):
  groq    free cloud API that serves open-weight models (default)
  ollama  the same kind of models on your own laptop (16 GB RAM or more)
  mock    no network at all: canned answers, for tests and offline practice

The key can come from a .env file OR from a GitHub Codespaces secret
(both end up as the environment variable GROQ_API_KEY).

Day 4 (version 4): the error handling is now deliberate, like a pipeline's retry policy.
  429 rate limit      wait and retry the SAME model (honour Retry-After), then try the next model
  404 / 400           this model name is unknown or retired for your key: skip to the next model at once
  401                 the key is wrong: stop at once, no other model will work either
  5xx, timeout        retry with backoff, then the next model
  every model failed  raise an error that says what happened to EACH model (Day 3 only showed the last one)
Override the model list without editing code:  LLM_MODELS=llama-3.1-8b-instant,openai/gpt-oss-20b
Every call writes one JSON log line (see obs.py) with model, attempt, status, latency and tokens.

Day 7 (version 5): chat() takes an optional model_list for ONE call. The AI judge uses it to run on a
different model than the one that wrote the answer (a reviewer should not mark their own homework).
Nothing else changed: every Day 1-6 script works as before.
"""
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from obs import log  # noqa: E402

PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()

# Tried in order: if the first model is busy or retired, the next one answers.
MODELS = {
    "groq": ["openai/gpt-oss-20b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    "ollama": [os.getenv("OLLAMA_MODEL", "qwen3:4b")],
    "mock": ["mock-model"],
}
MAX_TRIES_PER_MODEL = int(os.getenv("LLM_MAX_TRIES", "3"))  # first try + 2 retries
MAX_WAIT_SECONDS = 20  # a longer Retry-After means a daily limit: waiting here won't help


class RateLimited(Exception):
    """Every model said 429. retry_after = seconds the provider asked us to wait (or None)."""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class ModelError(Exception):
    """Every model failed for a reason other than rate limits (unknown model, provider down...)."""


class Usage:
    """Same shape as the API's usage object, so mock answers look real."""

    def __init__(self, prompt_tokens=0, completion_tokens=0):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


def models():
    """The model list for this provider; LLM_MODELS (comma-separated) overrides it."""
    override = os.getenv("LLM_MODELS", "").strip()
    if override:
        return [m.strip() for m in override.split(",") if m.strip()]
    return MODELS[PROVIDER]


def _client():
    from openai import OpenAI

    if PROVIDER == "ollama":
        return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key.startswith("gsk_your"):
        raise SystemExit("GROQ_API_KEY is missing: add it as a Codespaces secret or in .env (Day 2, step 1.4).")
    # max_retries=0: the openai library would otherwise retry quietly on its own; we want one policy, ours.
    return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key, max_retries=0, timeout=60)


def _call(client, kwargs):
    """The only line that talks to the network. Tests replace it with a fake."""
    return client.chat.completions.create(**kwargs)


_sleep = time.sleep  # tests replace it, so they don't really wait


def status_of(error):
    """HTTP status of an API error (429, 404...), or None for network errors and timeouts."""
    return getattr(error, "status_code", None)


def wait_seconds(error, attempt):
    """Retry-After header if the provider sent one, else exponential backoff: 1, 2, 4 seconds."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(2 ** (attempt - 1))


# Mock answers: a list per key, one item per attempt (used by tests and --mock).
MOCK_ANSWERS = {}


def chat(messages, temperature=0.2, max_tokens=1200, json_mode=False, mock_key=None, model_list=None):
    """Send messages to the model. Returns (text, usage, model_name).
    model_list (Day 7): models to try for THIS call only, in order; default = models()."""
    if PROVIDER == "mock":
        answers = MOCK_ANSWERS.get(mock_key) or ['{"note": "no mock answer"}']
        text = answers.pop(0) if len(answers) > 1 else answers[0]
        usage = Usage(len(json.dumps(messages)) // 4, len(text) // 4)
        log("llm_call", provider="mock", model="mock-model", attempt=1, status=200, latency_ms=0,
            prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens, mock_key=mock_key)
        return text, usage, "mock-model"

    client = _client()
    outcome = {}  # model -> what finally happened to it, for one clear error message
    waits = []
    for model in (model_list or models()):
        kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            kwargs["extra_body"] = {"reasoning_effort": "low"}  # keep thinking short and cheap
        for attempt in range(1, MAX_TRIES_PER_MODEL + 1):
            start = time.perf_counter()
            try:
                r = _call(client, kwargs)
            except Exception as e:
                status = status_of(e)
                ms = round((time.perf_counter() - start) * 1000)
                outcome[model] = status or type(e).__name__
                log("llm_error", provider=PROVIDER, model=model, attempt=attempt, status=status,
                    error=type(e).__name__, latency_ms=ms)
                if status == 401:
                    raise SystemExit("401 from the provider: the API key is wrong or revoked. "
                                     "Create a new key and update the Codespaces secret.") from e
                if status in (400, 404):
                    break  # unknown or retired model (or a request this model can't take): next model
                retryable = status == 429 or status is None or status >= 500
                if not retryable or attempt == MAX_TRIES_PER_MODEL:
                    break
                wait = wait_seconds(e, attempt)
                if status == 429:
                    waits.append(wait)
                if wait > MAX_WAIT_SECONDS:
                    log("llm_skip_model", model=model, reason=f"asked to wait {wait:.0f}s (daily limit?)")
                    break
                log("llm_wait", model=model, attempt=attempt, seconds=wait)
                _sleep(wait)
                continue
            usage = r.usage
            log("llm_call", provider=PROVIDER, model=model, attempt=attempt, status=200,
                latency_ms=round((time.perf_counter() - start) * 1000),
                prompt_tokens=getattr(usage, "prompt_tokens", 0),
                completion_tokens=getattr(usage, "completion_tokens", 0))
            return r.choices[0].message.content or "", usage, model

    summary = "; ".join(f"{m} -> {o}" for m, o in outcome.items())
    if outcome and all(o == 429 for o in outcome.values()):
        raise RateLimited(f"rate-limited on every model ({summary})", retry_after=min(waits) if waits else None)
    raise ModelError(f"every model failed ({summary})")
