"""Day 1: your first call to an open-weight model.
Run from the course folder:  python day01/first_ai_call.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "import llm" works
from llm import chat

messages = [
    {"role": "system", "content": "You are a precise senior engineer. Answer in at most 5 short lines."},
    {"role": "user", "content": "I design Databricks lakehouses. In 5 lines: what is a large language model, "
                                "and how is an LLM application like a data pipeline?"},
]

answer, usage, model = chat(messages, temperature=0.2, max_tokens=600)
print("MODEL:", model)
print("ANSWER:")
print(answer.strip())
print()
print("Tokens: prompt", usage.prompt_tokens, "+ answer", usage.completion_tokens, "=", usage.total_tokens)
