"""Day 7: an AI judge. A second model reads the answer and the sources and says whether every claim is
supported, and whether the answer actually answers the question.

Why: day06/faithfulness.py only checks NUMBERS and citation ids. It passes
    "The bird strike is extraordinary, so no meals are owed. [BW-1.4#1]"
because there is no number in it and BW-1.4#1 was really given. The binder says the opposite.
Catching a wrong SENTENCE needs something that reads meaning: a human, or a model used as a judge.

Data-engineering view: the judge is a second, independent DQ rule. A reconciliation check (numbers)
plus a semantic check (claims). And like any DQ rule you test it on known-good and known-bad rows
BEFORE you trust it (eval_judge.py), because a judge is also a model and can be wrong.

Three rules of a judge you can run in production:
  1. Different model from the one that wrote the answer (JUDGE_MODELS), so it doesn't share its blind spots.
  2. Narrow, written rubric, JSON verdict, temperature 0: a checklist, not an opinion.
  3. Fail CLOSED: if the judge errors or returns junk, the answer is held for a supervisor, never shown.

Run from the course folder:
    python day07/judge.py --mock        # one demo case with the word-overlap mock judge
"""
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Literal, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "day05"))

if "--mock" in sys.argv:
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBED_PROVIDER"] = "hash"
    os.environ.setdefault("LOG_QUIET", "1")

from pydantic import BaseModel, Field, ValidationError  # noqa: E402

import llm  # noqa: E402
from obs import log  # noqa: E402

# A different model family from the answering model (gpt-oss-20b) first; gpt-oss as a fallback.
# Override without code changes: JUDGE_MODELS=openai/gpt-oss-20b (Exercise 2 compares the two).
DEFAULT_JUDGE_MODELS = "llama-3.3-70b-versatile,openai/gpt-oss-20b"


def judge_models():
    raw = os.getenv("JUDGE_MODELS", DEFAULT_JUDGE_MODELS)
    return [m.strip() for m in raw.split(",") if m.strip()]


class Claim(BaseModel):
    claim: str = Field(min_length=1, max_length=400)
    supported: bool
    source: Optional[str] = None  # the id that supports it, or null


class Verdict(BaseModel):
    """The judge's contract. verdict must agree with the claims (checked in parse_verdict)."""
    claims: List[Claim] = Field(min_length=1, max_length=8)
    answers_question: bool
    verdict: Literal["pass", "fail"]
    reason: str = Field(min_length=1, max_length=300)


JUDGE_SYSTEM = """You are an auditor for an airline's customer-care copilot. You check ONE answer against the sources it cites.
You do not answer the question yourself and you do not use your own knowledge of airline rules or EU law.
Steps:
1. Split the answer into its separate claims (one fact or promise each; at most 8).
2. For each claim decide: supported = true only if the cited sources state it or directly imply it.
   A claim that adds a promise, a condition, an exception or a person/team that the sources do not mention is NOT supported.
   A claim that says the opposite of a source is NOT supported.
3. answers_question = true if the answer responds to what was asked (a correct but off-topic answer is false).
4. verdict = "pass" only if every claim is supported AND answers_question is true; otherwise "fail".
Return only JSON:
{"claims": [{"claim": "...", "supported": true, "source": "BW-3.2#1"}], "answers_question": true, "verdict": "pass", "reason": "one short sentence"}"""


def build_judge_messages(question, answer_text, sources):
    """sources: {chunk_id: text} = the CITED chunks only (what the answer claims to rest on)."""
    src = "\n\n".join(f"[{cid}]\n{text}" for cid, text in sources.items()) or "(no sources cited)"
    user = f"Question from the agent: {question}\n\nAnswer to check:\n{answer_text}\n\nCited sources:\n\n{src}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text):
    """Model text -> (Verdict or None, problem). A verdict that contradicts its own claims is junk too."""
    try:
        v = Verdict.model_validate(json.loads(text))
    except json.JSONDecodeError as e:
        return None, f"judge returned invalid JSON: {e.msg}"
    except ValidationError as e:
        err = e.errors()[0]
        return None, f"judge broke its contract: {'.'.join(map(str, err['loc']))}: {err['msg']}"
    should_pass = all(c.supported for c in v.claims) and v.answers_question
    if (v.verdict == "pass") != should_pass:
        return None, "judge verdict contradicts its own claims"
    return v, None


def judge(question, answer_text, sources, mock_key=None):
    """Returns {verdict: pass|fail|error, reason, unsupported, model, tokens, attempts}.
    verdict 'error' means: the judge could not give a usable verdict. The caller must treat it as a FAIL
    (fail closed), exactly like a DQ job that crashes must not mark the table as clean."""
    messages = build_judge_messages(question, answer_text, sources)
    key = mock_key or f"judge:{answer_text}"
    if llm.PROVIDER == "mock" and key not in llm.MOCK_ANSWERS:
        llm.MOCK_ANSWERS[key] = [mock_judge(question, answer_text, sources)]
    out = {"verdict": "error", "reason": "", "unsupported": [], "model": None, "tokens": 0, "attempts": 0}
    for attempt in (1, 2):
        try:
            text, usage, model = llm.chat(messages, temperature=0, max_tokens=700, json_mode=True,
                                          mock_key=key, model_list=judge_models())
        except (llm.RateLimited, llm.ModelError) as e:
            out["reason"] = f"judge unavailable: {type(e).__name__}"
            log("judge_error", error=type(e).__name__)
            return out
        out.update(attempts=attempt, model=model, tokens=out["tokens"] + usage.total_tokens)
        v, problem = parse_verdict(text)
        if v is not None:
            out.update(verdict=v.verdict, reason=v.reason,
                       unsupported=[c.claim for c in v.claims if not c.supported])
            if not v.answers_question:
                out["unsupported"].append("(does not answer the question)")
            log("judge_verdict", verdict=v.verdict, attempts=attempt, model=model)
            return out
        out["reason"] = problem
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "user", "content": f"{problem}. Return the JSON again, following the steps."}]
    log("judge_error", error="unusable verdict", reason=out["reason"])
    return out


# ---- Mock judge: no network. A word-overlap heuristic, NOT a real judge. ----------------------------
WORD = re.compile(r"[a-z]+")
SMALL = set("""a an the and or of to in on at for by with from is are was were be been it its this that these those
as if then so do does did not no can may must will would should you your they their per each any all also
only when what which who how there here than very""".split())
NEGATIONS = {"no", "not", "never", "none", "nothing"}


def _content_words(text):
    return {w for w in WORD.findall(text.lower()) if w not in SMALL and len(w) > 2}


def mock_judge(question, answer_text, sources):
    """Each sentence is 'supported' when 85% of its content words appear in the cited sources, and it
    does not add a negation word the sources don't use. It reads SPELLING, never meaning, so it misses
    a claim built from source words in the wrong order. Like the hash embedder: tests plumbing only."""
    src = " ".join(sources.values()).lower()
    src_words = _content_words(src)
    src_neg = {w for w in WORD.findall(src) if w in NEGATIONS}
    clean = re.sub(r"\[[A-Z]{2}-[\d.]+#\d+\]", " ", answer_text)
    claims = []
    for sentence in [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()][:8]:
        words = _content_words(sentence)
        share = len(words & src_words) / len(words) if words else 1.0
        added_neg = {w for w in WORD.findall(sentence.lower()) if w in NEGATIONS} - src_neg
        claims.append({"claim": sentence[:400], "supported": share >= 0.85 and not added_neg,
                       "source": next(iter(sources), None)})
    if not claims:
        claims = [{"claim": "(empty answer)", "supported": False, "source": None}]
    answers = bool(_content_words(question) & _content_words(answer_text))
    ok = all(c["supported"] for c in claims) and answers
    return json.dumps({"claims": claims, "answers_question": answers, "verdict": "pass" if ok else "fail",
                       "reason": "word-overlap mock" + ("" if ok else ": a sentence uses words not in the sources")})


if __name__ == "__main__":
    srcs = {"BW-1.4#1": "No compensation is owed when the delay was caused by events outside the airline's control "
                        "... a bird strike that damages the aircraft ... The duty of care in section 3 applies in "
                        "every one of these cases."}
    ans = "The bird strike is extraordinary, so no meals or care are owed. [BW-1.4#1]"
    print(json.dumps(judge("Do we still get food after a bird strike?", ans, srcs), indent=2))
