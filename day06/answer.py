"""Day 6 build: the regulation copilot answers, with citations, and says "I can't find this" when it should.

The full RAG pipeline, every step a control you already know:
  1. chunk      binder.md -> chunks with ids (chunking.py)             = bronze -> silver
  2. retrieve   hybrid search, top k chunks (Day 5 retrieval.py)       = the lookup
  3. gate       best similarity below MIN_SIM? abstain, no model call  = reject before you spend
  4. generate   the model answers ONLY from the k chunks, as JSON      = the transform
  5. validate   contract (Pydantic) + faithfulness (faithfulness.py)   = DQ checks
  6. retry once with the exact problems, then quarantine               = reject table
Statuses: answered · abstained_retrieval · abstained_model · quarantined (goes to a supervisor).

Run from the course folder:
    python day06/answer.py "How much is the meal voucher at Vilnius?"
    python day06/answer.py "Can I take my cat in the cabin?" --show
    python day06/answer.py "meal voucher at Vilnius" --mock      # no network: hash embeddings + mock model
Options: --k 4 · --min-sim 0.60 · --chunker section|fixed · --show (print the chunks the model saw)
"""
import json
import os
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "day05"))
sys.path.insert(0, str(HERE))

if "--mock" in sys.argv:
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBED_PROVIDER"] = "hash"
    os.environ.setdefault("LOG_QUIET", "1")

from pydantic import BaseModel, Field, ValidationError  # noqa: E402

import llm  # noqa: E402
import day05.retrieval as R  # noqa: E402
import chunking  # noqa: E402
import faithfulness  # noqa: E402
from obs import log  # noqa: E402

CANT_FIND = "I can't find this in the approved binder. Please ask a supervisor."

# Starting points only. Similarity scales differ per embedding model, so you CALIBRATE this on
# labelled questions (Exercise 2), you don't guess it. bge-small gives fairly high cosines to everything.
DEFAULT_MIN_SIM = {"hash-mock": 0.20, "BAAI/bge-small-en-v1.5": 0.60}


class Answer(BaseModel):
    """The contract for the model's output, like a silver schema."""
    can_answer: bool
    answer: str = Field(min_length=1, max_length=900)
    citations: List[str] = Field(default_factory=list, max_length=4)


SYSTEM = """You help customer-care agents of BalticWings, an airline. Answer the agent's question using ONLY the numbered sources you are given.
Rules:
1. Use only facts that are in the sources. Do not use your own knowledge of airline rules or EU law.
2. Copy every amount, percentage, number of hours or days exactly as the source writes it.
3. After each sentence, put the id of the source it comes from in square brackets, for example [BW-3.2#1]. List every id you used in "citations".
4. If the sources do not contain the answer, return can_answer false, the answer "I can't find this in the approved binder. Please ask a supervisor." and an empty citations list. Do not guess.
5. Never promise a payment: say what the rule says; the claims team confirms final amounts.
6. At most 4 short sentences, in English, even if the question is in another language.
Return only JSON: {"can_answer": true or false, "answer": "...", "citations": ["BW-1.2#1"]}"""


def build_messages(question, chunks, version):
    sources = "\n\n".join(f"[{c['id']}] {c['title']}\n{c['text']}" for c in chunks)
    user = f"Sources (Passenger Care Binder, version {version}):\n\n{sources}\n\nQuestion from the agent: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse(text):
    """Model text -> (Answer or None, list of problems). Problems are sent back on the retry."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [f"not valid JSON: {e.msg}"]
    try:
        a = Answer.model_validate(data)
    except ValidationError as e:
        return None, [f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()]
    return a, []


class Copilot:
    """Build once (chunk + index: the batch step), then ask many questions."""

    def __init__(self, strategy="section", k=4, min_sim=None, chunk_kw=None):
        self.chunks = chunking.make_chunks(strategy, **(chunk_kw or {}))
        self.version = self.chunks[0]["version"]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.searcher = R.Searcher(passages=self.chunks, rrf_k=60)
        self.k = k
        name = self.searcher.embedder.name
        self.min_sim = min_sim if min_sim is not None else DEFAULT_MIN_SIM.get(name, 0.60)

    def retrieve(self, question):
        ids = self.searcher.search(question, "hybrid", self.k)
        sims = self.searcher.vector_scores(question)
        return [self.by_id[i] for i in ids], round(max(sims), 3)

    def ask(self, question, mock_key=None):
        chunks, top_sim = self.retrieve(question)
        out = {"question": question, "retrieved": [c["id"] for c in chunks], "top_sim": top_sim,
               "min_sim": self.min_sim, "attempts": 0, "model": None, "tokens": 0, "problems": []}
        if top_sim < self.min_sim:  # 3. the cheap gate: nothing in the binder looks close enough
            log("rag_abstain", reason="retrieval", top_sim=top_sim, min_sim=self.min_sim)
            return {**out, "status": "abstained_retrieval", "answer": CANT_FIND, "citations": []}

        given = {c["id"]: c["text"] for c in chunks}
        messages = build_messages(question, chunks, self.version)
        key = mock_key or f"rag:{question}"
        if llm.PROVIDER == "mock" and key not in llm.MOCK_ANSWERS:
            llm.MOCK_ANSWERS[key] = [mock_answer(question, chunks)]
        problems, answer = [], None
        for attempt in (1, 2):
            text, usage, model = llm.chat(messages, temperature=0, max_tokens=600, json_mode=True, mock_key=key)
            out.update(attempts=attempt, model=model, tokens=out["tokens"] + usage.total_tokens)
            answer, problems = parse(text)
            if answer is not None:
                problems = faithfulness.check(answer.model_dump(), given)
            if not problems:
                break
            log("rag_check_failed", attempt=attempt, problems=problems)
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Your answer failed these checks: " + "; ".join(problems)
                 + ". Answer again using ONLY the sources, copying numbers exactly, or set can_answer false."}]
        if problems:  # 6. still unfaithful after one retry: never shown to the agent
            log("rag_quarantined", problems=problems)
            return {**out, "status": "quarantined", "answer": CANT_FIND, "citations": [], "problems": problems,
                    "rejected": text}
        if not answer.can_answer:
            log("rag_abstain", reason="model", top_sim=top_sim)
            return {**out, "status": "abstained_model", "answer": CANT_FIND, "citations": []}
        log("rag_answered", citations=answer.citations, attempts=out["attempts"])
        return {**out, "status": "answered", "answer": answer.answer, "citations": answer.citations}


# ---- Mock model: no network. It copies the best-matching sentence of the best chunk. -------------
def mock_answer(question, chunks):
    """Tests the PLUMBING only (gate, contract, citations, checks, retry). Like the Day 3 mock v4 score,
    its answers say nothing about how good a real model is. It 'answers' when 2+ question words appear
    in a chunk, so it can answer a question the binder does not cover: faithful to the source, still wrong."""
    q = set(R.tokenize(question))
    best = None
    for c in chunks:
        for sentence in chunking.split_sentences(c["text"]):
            overlap = len(q & set(R.tokenize(sentence)))
            if best is None or overlap > best[0]:
                best = (overlap, sentence, c["id"])
    if best is None or best[0] < 2:
        return json.dumps({"can_answer": False, "answer": CANT_FIND, "citations": []})
    return json.dumps({"can_answer": True, "answer": f"{best[1]} [{best[2]}]", "citations": [best[2]]})


def arg(name, default=None, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def main():
    args = [a for i, a in enumerate(sys.argv[1:], start=1)
            if not a.startswith("--") and not sys.argv[i - 1] in ("--k", "--min-sim", "--chunker")]
    if not args:
        print(__doc__)
        return
    bot = Copilot(arg("--chunker", "section"), k=arg("--k", 4, int), min_sim=arg("--min-sim", None, float))
    r = bot.ask(args[0])
    print(f"Embedder: {bot.searcher.embedder.name}   model: {r['model'] or '-'}   binder {bot.version}")
    print(f"Retrieved: {', '.join(r['retrieved'])}   top similarity {r['top_sim']:.3f} (gate {r['min_sim']:.2f})")
    if "--show" in sys.argv:
        for cid in r["retrieved"]:
            print(f"\n  [{cid}] {bot.by_id[cid]['title']}\n  {bot.by_id[cid]['text'][:300]}...")
    print(f"\nSTATUS: {r['status']}   attempts: {r['attempts']}   tokens: {r['tokens']}")
    print(f"ANSWER: {r['answer']}")
    print(f"CITES:  {', '.join(r['citations']) or '-'}")
    if r["problems"]:
        print(f"PROBLEMS: {'; '.join(r['problems'])}")


if __name__ == "__main__":
    main()
