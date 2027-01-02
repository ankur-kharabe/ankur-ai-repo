# EU Regulation Copilot (Project 1)

> Fill in every [square bracket] with YOUR real numbers, then paste this into the README.md at the root of
> your repo (above or instead of the current text). Delete these two quote lines.

**What it does.** Customer-care agents at a (fictional) Baltic airline ask questions about passenger rights.
The copilot answers ONLY from the approved Passenger Care Binder, cites the rule it used, and says
"I can't find this" (and routes to a supervisor) instead of guessing. Built on open-weight models.

**Why it matters.** A wrong amount costs money and trust; a refusal costs an agent two minutes.
So the system is designed and measured around one number: wrong answers delivered = 0.

## How it works
1. **Chunk** the binder by section (ids like `BW-3.2#1`, binder version on every chunk)
2. **Retrieve** with hybrid search: BM25 + embeddings (`[bge-small-en-v1.5]`), fused with RRF
3. **Gate**: abstain when nothing is similar enough (no model call, no cost)
4. **Generate** with `[openai/gpt-oss-20b]`: JSON contract, numbers copied, a citation per sentence
5. **Check numbers and citations** (deterministic), retry once, quarantine
6. **AI judge** (`[llama-3.3-70b-versatile]`, a different model): every claim must be in the cited rule; fail closed
7. **Serve** with FastAPI: `POST /ask` returns answer, citations, binder version, request id

## Results (real runs, [date])
| Eval | Result |
|---|---|
| Retrieval, 17 labelled questions (hybrid hit@3) | [0.88] |
| Answers, 16 questions: correct / abstained / wrong delivered | [11/12] / [4/4] / [0] |
| Judge on 16 labelled answers: caught / false alarms | [x/9] / [y/7] |
| Cost of the judge | [+N% tokens, +M ms per question] |

## What I learned (honest limits)
- [The similarity gate stopped none of the out-of-scope questions in my run; the model's refusal did. So ...]
- [Fixed-size chunks: 8/12 correct and 1 wrong answer vs 11/12 and 0 by section, because ...]
- [Lithuanian question: still missed with the multilingual model; next step ...]
- 16 questions is a small test set: a real pilot needs a few hundred labelled agent questions.

## Run it
```bash
pip install -r requirements.txt
python -m pytest day05 day06 day07 -q          # offline tests, no key needed
python day07/eval_copilot.py                   # needs GROQ_API_KEY
uvicorn day07.service:app                      # then open /docs
```
Data: the airline, binder and questions are fictional; public rules are simplified from EU 261/2004,
1107/2006 and the Montreal Convention. Practice material, not legal advice.
