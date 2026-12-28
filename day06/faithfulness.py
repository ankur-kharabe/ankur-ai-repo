"""Day 6: is the answer faithful to its sources? A deterministic check you can run on every answer.

Faithful = every claim in the answer is supported by the passages it cites. The dangerous claims in a
compensation copilot are the NUMBERS (EUR 400, 21 days, 50 percent): a wrong one costs money or a
complaint. So this check is strict about numbers and citations, and leaves wording to the eval.

Data-engineering view: a reconciliation check between source and target. You don't trust a load
because it finished; you compare row counts and totals with the source. Here the "totals" are the
numbers in the answer, and the "source" is the cited chunks.

Checks (each problem is one short string; an empty list means PASS):
  1. an answer that is not an abstention cites at least one source
  2. every cited id was really given to the model (no invented ids like BW-9.9#1)
  3. every number in the answer appears in the CITED chunks (not just somewhere in the binder)
What it can NOT catch: a wrong sentence with no number in it ("care is not owed for weather").
That needs a human sample or an LLM judge (Day 7), and it is why the eval set also checks content.
"""
import re

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_in(text):
    """Numbers as strings, thousands separators removed: 'EUR 1,500.' -> {'1500'}; '#1' parts of ids are
    ignored because ids are removed before this is called."""
    found = set()
    for m in NUMBER.finditer(text):
        raw = m.group(0).rstrip(".,")
        found.add(raw.replace(",", ""))
    return found


def strip_citations(text):
    """Remove [BW-3.2#1] style markers so the section numbers in ids don't count as claimed numbers."""
    return re.sub(r"\[[A-Z]{2}-[\d.]+#\d+\]|\[FX-\d{3}\]", " ", text)


def check(answer, given):
    """answer: dict with answer, citations, can_answer. given: {chunk_id: chunk_text} sent to the model."""
    problems = []
    if not answer.get("can_answer", True):
        return problems  # an honest "I can't find this" makes no claims
    cited = list(answer.get("citations") or [])
    if not cited:
        problems.append("no citation: the answer does not say which rule it used")
    unknown = [c for c in cited if c not in given]
    if unknown:
        problems.append(f"cites ids that were not in the sources: {', '.join(unknown)}")
    source_text = " ".join(given[c] for c in cited if c in given)
    source_numbers = numbers_in(source_text)
    claimed = numbers_in(strip_citations(answer.get("answer", "")))
    unsupported = sorted(claimed - source_numbers, key=lambda s: (len(s), s))
    if unsupported:
        problems.append(f"numbers not in the cited sources: {', '.join(unsupported)}")
    return problems
