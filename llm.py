"""One place for model settings. Every script in the course imports from here.

Providers (set LLM_PROVIDER in .env or as an environment variable):
  groq    free cloud API that serves open-weight models (default)
  ollama  the same kind of models on your own laptop (16 GB RAM or more)
  mock    no network at all: canned answers, for tests and offline practice

The key can come from a .env file OR from a GitHub Codespaces secret
(both end up as the environment variable GROQ_API_KEY).
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()

# Tried in order: if the first model is busy or retired, the next one answers.
MODELS = {
    "groq": ["openai/gpt-oss-20b"],# "llama-3.3-70b-versatile"],#, "llama-3.1-8b-instant"],
    "ollama": [os.getenv("OLLAMA_MODEL", "qwen3:4b")],
    "mock": ["mock-model"],
}


class Usage:
    """Same shape as the API's usage object, so mock answers look real."""

    def __init__(self, prompt_tokens=0, completion_tokens=0):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


def _client():
    from openai import OpenAI

    if PROVIDER == "ollama":
        return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key.startswith("gsk_your"):
        raise SystemExit("GROQ_API_KEY is missing: add it as a Codespaces secret or in .env (Day 2, step 1.4).")
    return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)


# Mock answers: a list per key, one item per attempt (used by tests and --mock).
MOCK_ANSWERS = {}


def chat(messages, temperature=0.2, max_tokens=1200, json_mode=False, mock_key=None):
    """Send messages to the model. Returns (text, usage, model_name)."""
    if PROVIDER == "mock":
        answers = MOCK_ANSWERS.get(mock_key) or ['{"note": "no mock answer"}']
        text = answers.pop(0) if len(answers) > 1 else answers[0]
        return text, Usage(len(json.dumps(messages)) // 4, len(text) // 4), "mock-model"

    client = _client()
    last_error = None
    for model in MODELS[PROVIDER]:
        kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in model:
            kwargs["extra_body"] = {"reasoning_effort": "low"}  # keep thinking short and cheap
        try:
            r = client.chat.completions.create(**kwargs)
            return r.choices[0].message.content or "", r.usage, model
        except Exception as e:  # busy, retired or rate-limited: try the next model
            last_error = e
    raise last_error
