# EU Regulation Copilot — Project 1

**Evaluation date:** 2 January 2027  
**Project:** BalticWings EU Regulation Copilot (fictional training project)  
**Status:** Prototype implemented; offline checks passed; evaluation limitations documented.

## What it does

Customer-care agents at a fictional Baltic airline can ask questions about passenger rights. The copilot retrieves relevant passages from an approved passenger-care binder, answers only when the evidence is sufficiently relevant, and includes citations. If it cannot find reliable support, it abstains and directs the agent to a supervisor instead of guessing.

The prototype is designed around one operational safety goal: **avoid delivering unsupported answers**. A refusal may cost an agent a little time; a wrong answer can cost money and customer trust.

> This is a training prototype using fictional airline data and simplified public-rule material. It is not legal advice and must not be used to make real passenger-rights decisions.

## How it works

1. **Chunking:** Split the approved binder into passages and retain passage IDs and binder-version metadata.
2. **Retrieval:** Search with BM25 and vector similarity, then combine the rankings with Reciprocal Rank Fusion (RRF).
3. **Similarity gate:** Abstain when the best retrieved evidence does not meet the configured relevance threshold.
4. **Generation:** Ask the configured language model to answer using the retrieved evidence and return citations.
5. **Deterministic checks:** Check that cited passage IDs exist and that required numeric claims are supported. Retry once where configured.
6. **AI judge:** Run a separate judge against labelled cases. Judge failures are treated as failures (fail closed), not as successful evaluations.
7. **API:** Expose the copilot through FastAPI. `POST /ask` returns the answer status, answer text, citations, binder version, supervisor flag and latency. `GET /health` provides a health check.

## Architecture and implementation

- **API:** FastAPI
- **Generation model in the recorded run:** `openai/gpt-oss-20b` via Groq
- **Embedding model used in the retrieval evaluation:** `BAAI/bge-small-en-v1.5`
- **Retrieval methods evaluated:** BM25, vector search and hybrid retrieval (RRF)
- **API documentation:** `/docs`

The repository contains the implementation and evaluation scripts under `day07/`. The project uses fictional airline content and a fictional approved binder.

## Evaluation results

### Retrieval

The retrieval evaluation contained **17 labelled questions** and **19 passages**. Results recorded on 2 January 2027:

| Method | Hit@1 | Hit@3 | MRR | Questions missed at top 3 |
|---|---:|---:|---:|---|
| BM25 | 0.53 | 0.71 | 0.66 | Q01, Q04, Q05, Q08, Q17 |
| Vector | 0.82 | 0.88 | 0.87 | Q01, Q17 |
| Hybrid (RRF) | 0.71 | 0.88 | 0.80 | Q01, Q17 |

**Retrieval gate: FAIL.** The configured acceptance target was hybrid Hit@3 ≥ 0.90 with no exact-code question missed. The observed hybrid Hit@3 was 0.88, and Q17 was still missed. The vector method had a higher Hit@1 and MRR in this run, so hybrid retrieval did not outperform vector retrieval on these metrics. More investigation is needed before choosing the production retrieval strategy.

### Answer evaluation

The answer evaluation covered **16 questions**:

| Outcome | Result |
|---|---:|
| Correct answers among 12 answerable questions | 11/12 |
| Correct abstentions among 4 out-of-scope questions | 4/4 |
| Wrong answers delivered | 0 |

The run therefore delivered no wrong answers in this small test set. One answerable question was not answered correctly, so answer quality is not yet perfect.

### AI judge evaluation

The judge evaluation is **inconclusive**. The recorded judge calls encountered provider rate limits (`429 RateLimitError`). The evaluation script failed closed, recording judge errors rather than treating those cases as passes.

Do not interpret the fail-closed output as evidence that the judge successfully caught all unsupported claims. A valid judge result requires a complete run with successful judge responses. Repeat the judge evaluation when provider capacity is available, then record:
- number of labelled unsupported answers caught;
- number of supported answers incorrectly flagged;
- number of judge errors and retries;
- judge token usage and latency.

### Cost and latency

Token usage and latency were logged for individual model calls, but a reliable aggregate judge cost was not established because the judge run was rate-limited. No aggregate cost figure is claimed here. Calculate cost from a complete, successful run before using it in a pilot business case.

## What I learned and current limitations

- The similarity gate did not catch the out-of-scope questions in the recorded run; the model's own refusal behaviour did. The gate therefore needs better calibration and evaluation, not simply a lower threshold.
- Section-based chunking performed better than the earlier fixed-size chunking experiment in the recorded answer evaluation. The result should be confirmed on a larger labelled set before treating it as a general conclusion.
- The Lithuanian-language query was still missed in the retrieval experiment. Multilingual retrieval needs further testing with Lithuanian examples and relevant binder passages.
- Q17 remains a retrieval miss. Its expected relevant passage is P11, but the evaluated vector and hybrid top-three results did not retrieve P11. Inspecting the query wording, passage content and labels is the next diagnostic step. Any label change must be justified by the binder's meaning, not made merely to improve the score.
- The labelled evaluation set is small: 17 retrieval questions and 16 answer questions. It is useful for development feedback, but insufficient to establish production readiness.
- The judge evaluation must be rerun successfully after the provider rate-limit issue is resolved.
- Before a real pilot, expand the labelled dataset, include more languages and edge cases, verify citation correctness, test prompt-injection and unsupported-claim scenarios, and obtain legal and operational review.

## Running the project

Create and activate a Python virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Run the offline tests:

```bash
python -m pytest day05 day06 day07 -q
```

Run the copilot evaluation (requires the configured Groq API key and provider access):

```bash
python day07/eval_copilot.py
```

Start the API:

```bash
uvicorn day07.service:app --host 0.0.0.0 --port 8000
```

Then open `/docs` on the running service to try `POST /ask` and `GET /health`.

## Safety and scope

- The copilot must answer only from the approved binder and provide passage citations.
- If evidence is missing or confidence is insufficient, it should abstain and route the case to a supervisor.
- Numeric claims and citations should be checked deterministically where possible.
- A failed or rate-limited judge must never be reported as a successful judge evaluation.
- The fictional binder and airline are for practice only. This prototype is not legal advice and is not approved for live customer use.

## Next steps

1. Diagnose Q17 and verify whether P11 is genuinely the correct supporting passage for the question.
2. Improve retrieval and rerun the 17-question evaluation; keep the acceptance threshold unchanged until the cause of the miss is understood.
3. Rerun the judge evaluation after resolving rate limits and record real catch/false-alarm metrics.
4. Expand the labelled evaluation set, including Lithuanian questions and out-of-scope examples.
5. Run end-to-end API tests and review the operational escalation path before any pilot.
