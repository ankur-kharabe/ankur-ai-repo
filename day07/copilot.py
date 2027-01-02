"""Day 7: the copilot, version 2. Day 6's pipeline plus two changes from your Day 6 report:

  prompt v2   rule 7: when the rule DEPENDS on a fact the question doesn't give (A08: was a new flight
              offered?), answer with the condition instead of refusing. Your real run's only miss.
  judge       step 7: after the number check passes, a second model checks every claim (judge.py).
              fail  -> status held_by_judge   (the agent sees "can't find", a supervisor sees the answer)
              error -> status held_judge_error (fail closed: never show an unchecked answer)

Your real Day 6 eval showed why step 7 matters: all 4 out-of-scope questions had top similarity
0.607-0.744, ABOVE the 0.60 gate. The gate stopped none of them; the model's can_answer stopped all 4.
One layer did all the work. Defence in depth = every layer tested, none trusted alone.

The pipeline, every step a control:
  1 chunk  2 retrieve  3 similarity gate  4 generate (prompt v1|v2)  5 contract + numbers  6 retry/quarantine
  7 judge (new)  ->  answered | abstained_retrieval | abstained_model | quarantined | held_by_judge | held_judge_error

Run from the course folder:
    python day07/copilot.py "The airline cancelled my flight 10 days before departure. Is compensation owed?"
    python day07/copilot.py "..." --prompt v1 --no-judge      # Day 6 behaviour
    python day07/copilot.py "meal voucher at Vilnius" --mock
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "day05", ROOT / "day06", HERE):
    sys.path.insert(0, str(p))

if "--mock" in sys.argv:
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBED_PROVIDER"] = "hash"
    os.environ.setdefault("LOG_QUIET", "1")

import answer as A  # noqa: E402  (Day 6: Copilot, parse, mock_answer, CANT_FIND)
import faithfulness  # noqa: E402
import judge as J  # noqa: E402
from obs import log  # noqa: E402

llm = A.llm
CANT_FIND = A.CANT_FIND

RULE_7 = """7. If the sources contain the rule but the answer DEPENDS on a fact the question does not give (an offer that was or was not made, a distance, a cause), do NOT refuse: return can_answer true and state the rule with its condition, for example "Compensation is owed unless ... [BW-2.2#1]". Use can_answer false only when no source covers the topic at all."""

PROMPTS = {
    "v1": A.SYSTEM,
    "v2": A.SYSTEM.replace("\nReturn only JSON:", "\n" + RULE_7 + "\nReturn only JSON:"),
}


def build_messages(question, chunks, version, prompt="v2"):
    if prompt not in PROMPTS:
        raise ValueError(f"unknown prompt version: {prompt} (use {', '.join(PROMPTS)})")
    msgs = A.build_messages(question, chunks, version)
    msgs[0]["content"] = PROMPTS[prompt]
    return msgs


class Copilot2(A.Copilot):
    """Same index as Day 6 (inherits __init__ and retrieve); ask() adds the prompt choice and the judge."""

    def __init__(self, strategy="section", k=4, min_sim=None, prompt="v2", use_judge=True):
        super().__init__(strategy, k=k, min_sim=min_sim)
        if prompt not in PROMPTS:
            raise ValueError(f"unknown prompt version: {prompt} (use {', '.join(PROMPTS)})")
        self.prompt, self.use_judge = prompt, use_judge

    def ask(self, question, mock_key=None, judge_key=None):
        t0 = time.perf_counter()
        chunks, top_sim = self.retrieve(question)                          # 2. retrieve
        out = {"question": question, "retrieved": [c["id"] for c in chunks], "top_sim": top_sim,
               "min_sim": self.min_sim, "prompt": self.prompt, "binder_version": self.version, "attempts": 0,
               "model": None, "tokens": 0, "problems": [], "judge": None, "judge_tokens": 0}

        def finish(status, answer=CANT_FIND, citations=(), **extra):
            log("rag_done", status=status, top_sim=top_sim, prompt=self.prompt)
            return {**out, **extra, "status": status, "answer": answer, "citations": list(citations),
                    "latency_ms": round((time.perf_counter() - t0) * 1000)}

        if top_sim < self.min_sim:                                          # 3. cheap gate
            return finish("abstained_retrieval")
        given = {c["id"]: c["text"] for c in chunks}
        messages = build_messages(question, chunks, self.version, self.prompt)
        key = mock_key or f"rag2:{self.prompt}:{question}"
        if llm.PROVIDER == "mock" and key not in llm.MOCK_ANSWERS:
            llm.MOCK_ANSWERS[key] = [A.mock_answer(question, chunks)]
        answer, problems, text = None, [], ""
        for attempt in (1, 2):                                              # 4. generate, 5. check, 6. retry
            text, usage, model = llm.chat(messages, temperature=0, max_tokens=600, json_mode=True, mock_key=key)
            out.update(attempts=attempt, model=model, tokens=out["tokens"] + usage.total_tokens)
            answer, problems = A.parse(text)
            if answer is not None:
                problems = faithfulness.check(answer.model_dump(), given)
            if not problems:
                break
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Your answer failed these checks: " + "; ".join(problems)
                 + ". Answer again using ONLY the sources, copying numbers exactly, or set can_answer false."}]
        if problems:
            return finish("quarantined", problems=problems, rejected=text)
        if not answer.can_answer:
            return finish("abstained_model")
        if not self.use_judge:
            return finish("answered", answer.answer, answer.citations)

        cited = {cid: given[cid] for cid in answer.citations}               # 7. the judge (new)
        v = J.judge(question, answer.answer, cited, mock_key=judge_key)
        out.update(judge=v, judge_tokens=v["tokens"])
        if v["verdict"] == "pass":
            return finish("answered", answer.answer, answer.citations)
        status = "held_by_judge" if v["verdict"] == "fail" else "held_judge_error"
        # The agent sees "can't find"; the held answer + reason go to the supervisor queue (here: the result row).
        return finish(status, held_answer=answer.answer, held_citations=answer.citations)


def main():
    args = [a for i, a in enumerate(sys.argv[1:], start=1)
            if not a.startswith("--") and sys.argv[i - 1] not in ("--k", "--min-sim", "--prompt")]
    if not args:
        print(__doc__)
        return
    bot = Copilot2(k=A.arg("--k", 4, int), min_sim=A.arg("--min-sim", None, float),
                   prompt=A.arg("--prompt", "v2"), use_judge="--no-judge" not in sys.argv)
    r = bot.ask(args[0])
    print(f"Embedder: {bot.searcher.embedder.name}   prompt {r['prompt']}   judge: "
          f"{', '.join(J.judge_models()) if bot.use_judge else 'off'}   binder {r['binder_version']}")
    print(f"Retrieved: {', '.join(r['retrieved'])}   top similarity {r['top_sim']:.3f} (gate {r['min_sim']:.2f})")
    print(f"\nSTATUS: {r['status']}   answer model: {r['model'] or '-'}   tokens: {r['tokens']} + judge "
          f"{r['judge_tokens']}   {r['latency_ms']} ms")
    print(f"ANSWER: {r['answer']}")
    print(f"CITES:  {', '.join(r['citations']) or '-'}")
    if r.get("held_answer"):
        print(f"HELD FOR SUPERVISOR: {r['held_answer']}")
    if r["judge"]:
        j = r["judge"]
        print(f"JUDGE:  {j['verdict']} ({j['model']}) {j['reason']}")
        for claim in j["unsupported"]:
            print(f"        unsupported: {claim}")


if __name__ == "__main__":
    main()
