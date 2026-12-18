"""Day 1 build: messy multilingual incident notes -> validated rows (bronze -> silver).

Run from the course folder:
    python day01/extract_incidents.py          # real model (Groq or Ollama)
    python day01/extract_incidents.py --mock   # no network: canned answers, same pipeline
Writes day01/incidents_silver.jsonl and prints a summary table.
"""
import json
import sys
import time
from pathlib import Path
from typing import Literal, Optional
from pydantic import model_validator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel, Field, ValidationError

HERE = Path(__file__).resolve().parent

if "--mock" in sys.argv:
    import os
    os.environ["LLM_PROVIDER"] = "mock"
import llm  # noqa: E402  (import after the provider is chosen)

if "--mock" in sys.argv:
    llm.PROVIDER = "mock"


# 1. The contract: what a clean row must look like (your silver-table schema)
class Incident(BaseModel):
    incident_id: str = Field(pattern=r"^INC-\d{3}$")
    airport_city: str
    country: str = Field(pattern=r"^[A-Z]{2}$", description="ISO 3166 two-letter code")
    category: Literal["delayed", "damaged", "lost", "misrouted", "security", "other"]
    bag_count: Optional[int] = Field(default=None, ge=1, description="null if the note does not say")
    flight: Optional[str] = Field(default=None, pattern=r"^[A-Z0-9]{2}\d{1,4}$")
    severity: Literal["low", "medium", "high"]
    needs_human: bool
    summary_en: str = Field(max_length=160)

    @model_validator(mode="after")
    def check_business_rules(self)->"Incident":
        if self.severity== "high" and not self.needs_human:
            raise ValueError("High severity incidents must have needs_human=True")
        if self.category=="security" and self.severity != "high":
            raise ValueError("Security incidents must have severity='high'")
        return self       

SYSTEM = """You turn airport baggage incident notes into one JSON object.
Notes can be in any language; always write summary_en in English.
Return ONLY a JSON object with exactly these keys:
incident_id, airport_city, country (ISO two-letter code), category (one of: delayed, damaged, lost,
misrouted, security, other), bag_count (integer >= 1, or null if the note does not say),
flight (like LH1287, or null), severity (low, medium or high), needs_human (true or false),
summary_en (one sentence, max 160 characters).
Rules: never guess a number that is not in the note. severity high = safety, security or a repeated
problem; needs_human = true when severity is high, a passenger wants compensation, or a count is unknown."""


def read_notes(path):
    """Bronze: split the raw file into one text block per incident."""
    blocks = [b.strip() for b in path.read_text(encoding="utf-8").split("---")]
    return [b for b in blocks if b]


def extract(note, max_attempts=2):
    """Ask the model for JSON, validate it, and retry once with the error if it fails."""
    incident_id = note.splitlines()[0].replace("ID:", "").strip()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": note}]
    tokens = 0
    for attempt in range(1, max_attempts + 1):
        text, usage, model = llm.chat(messages, temperature=0, json_mode=True, mock_key=incident_id)
        tokens += usage.total_tokens
        try:
            row = Incident.model_validate_json(text)
            return row, attempt, tokens, None
        except ValidationError as e:
            error = e.errors()[0]
            problem = f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
            # Feed the exact error back, like a data-quality check that rejects a record.
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That JSON failed validation ({problem}). Fix it and return the full JSON again."},
            ]
    return None, max_attempts, tokens, problem


def main():
    notes = read_notes(HERE / "incidents.txt")
    out_path = HERE / "incidents_silver.jsonl"
    good, rejected, total_tokens = [], [], 0
    start = time.time()
    for note in notes:
        row, attempts, tokens, problem = extract(note)
        total_tokens += tokens
        if row:
            good.append(row)
            flag = " (fixed on retry)" if attempts > 1 else ""
            print(f"OK   {row.incident_id}  {row.category:<9} sev={row.severity:<6} human={row.needs_human}{flag}")
        else:
            rejected.append(note.splitlines()[0])
            print(f"FAIL {note.splitlines()[0]}  -> quarantined: {problem}")

    with out_path.open("w", encoding="utf-8") as f:
        for row in good:
            f.write(row.model_dump_json() + "\n")

    print()
    print(f"Rows: {len(good)} valid, {len(rejected)} quarantined, of {len(notes)} notes")
    print(f"Needs a human: {sum(r.needs_human for r in good)}   High severity: {sum(r.severity == 'high' for r in good)}")
    print(f"Tokens: {total_tokens}   Time: {time.time() - start:.1f}s   Written: {out_path.name}")


# Canned answers for --mock and the tests. INC-006 fails validation first (bag_count 0), then is fixed.
llm.MOCK_ANSWERS.update({
    "INC-001": ['{"incident_id":"INC-001","airport_city":"Vilnius","country":"LT","category":"delayed","bag_count":2,"flight":"BT341","severity":"low","needs_human":false,"summary_en":"Two bags missed the BT341 connection to Riga and are being rebooked."}'],
    "INC-002": ['{"incident_id":"INC-002","airport_city":"Frankfurt","country":"DE","category":"damaged","bag_count":1,"flight":"LH1287","severity":"medium","needs_human":true,"summary_en":"One suitcase from LH1287 was damaged while unloading; the passenger wants compensation."}'],
    "INC-003": ['{"incident_id":"INC-003","airport_city":"Amsterdam","country":"NL","category":"delayed","bag_count":3,"flight":"KL1771","severity":"medium","needs_human":false,"summary_en":"Three KL1771 bags are stuck in the sorting hall because the line 7 scanner is down."}'],
    "INC-004": ['{"incident_id":"INC-004","airport_city":"Dublin","country":"IE","category":"security","bag_count":1,"flight":null,"severity":"high","needs_human":true,"summary_en":"An unattended bag at gate B12 closed the area and police are on site."}'],
    "INC-005": ['{"incident_id":"INC-005","airport_city":"Lisbon","country":"PT","category":"lost","bag_count":1,"flight":"TP1351","severity":"high","needs_human":true,"summary_en":"A suitcase from TP1351 never arrived; it is the third complaint about this route today."}'],
    "INC-006": [
        '{"incident_id":"INC-006","airport_city":"Vilnius","country":"LT","category":"misrouted","bag_count":0,"flight":"FR2911","severity":"high","needs_human":true,"summary_en":"A repeated tag reader fault sent an unknown number of bags to the wrong chute."}',
        '{"incident_id":"INC-006","airport_city":"Vilnius","country":"LT","category":"misrouted","bag_count":null,"flight":"FR2911","severity":"high","needs_human":true,"summary_en":"A repeated tag reader fault sent an unknown number of bags to the wrong chute."}',
    ],
})

if __name__ == "__main__":
    main()
