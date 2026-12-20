"""Day 2: the extractor as a reusable module (contract + extract with retry), prompt version as a parameter.

The Incident contract now includes cross-field business rules (our version of Day 1, Exercise 2).
"""
import sys
import time
from pathlib import Path
from typing import Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # course root, for "import llm"
sys.path.insert(0, str(Path(__file__).resolve().parent))         # day02, for "import prompts"

from pydantic import BaseModel, Field, ValidationError, model_validator  # noqa: E402

import llm  # noqa: E402
from prompts import build_messages  # noqa: E402


class Incident(BaseModel):
    incident_id: str = Field(pattern=r"^INC-\d{3}$")
    airport_city: str
    country: str = Field(pattern=r"^[A-Z]{2}$")
    category: Literal["delayed", "damaged", "lost", "misrouted", "security", "other"]
    bag_count: Optional[int] = Field(default=None, ge=1)
    flight: Optional[str] = Field(default=None, pattern=r"^[A-Z0-9]{2}\d{1,4}$")
    severity: Literal["low", "medium", "high"]
    needs_human: bool
    summary_en: str = Field(max_length=160)

    @model_validator(mode="after")
    def business_rules(self):
        # Rules that span two fields: a single-column check can't see them.
        if self.severity == "high" and not self.needs_human:
            raise ValueError("severity is high, so needs_human must be true")
        if self.category == "security" and self.severity != "high":
            raise ValueError("category security must have severity high")
        if self.bag_count is None and not self.needs_human :
                    raise ValueError("unknown bag count requires human review")
        return self


def read_notes(path):
    """Bronze: one text block per incident, split on lines of ---."""
    blocks = [b.strip() for b in Path(path).read_text(encoding="utf-8").split("---")]
    return [b for b in blocks if b]


def note_id(note):
    return note.splitlines()[0].replace("ID:", "").strip()


def extract(note, version="v1", max_attempts=2):
    """Returns a dict: row (Incident or None), attempts, prompt_tokens, completion_tokens, seconds, model, problem."""
    incident_id = note_id(note)
    messages = build_messages(version, note)
    result = dict(row=None, attempts=0, prompt_tokens=0, completion_tokens=0, seconds=0.0, model="", problem=None)
    start = time.perf_counter()
    for attempt in range(1, max_attempts + 1):
        text, usage, model = llm.chat(messages, temperature=0, json_mode=True, mock_key=f"{version}:{incident_id}")
        result["attempts"] = attempt
        result["model"] = model
        result["prompt_tokens"] += usage.prompt_tokens
        result["completion_tokens"] += usage.completion_tokens
        try:
            result["row"] = Incident.model_validate_json(text)
            result["problem"] = None
            break
        except ValidationError as e:
            err = e.errors()[0]
            where = ".".join(map(str, err["loc"])) or "row"
            result["problem"] = f"{where}: {err['msg']}"
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That JSON failed validation ({result['problem']}). Fix it and return the full JSON again."},
            ]
    result["seconds"] = time.perf_counter() - start
    return result
