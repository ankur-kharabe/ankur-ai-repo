"""Run with:  python -m pytest day01 -q   (no network needed)"""
import os
import sys
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv.append("--mock")

import extract_incidents as ex  # noqa: E402


def test_valid_row_parses():
    row, attempts, _, _ = ex.extract("ID: INC-002\nsome note")
    assert row.country == "DE" and row.needs_human is True and attempts == 1


def test_bad_count_is_retried_and_fixed():
    row, attempts, _, _ = ex.extract("ID: INC-006\nsome note")
    assert attempts == 2 and row.bag_count is None


def test_schema_rejects_bad_country():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ex.Incident(incident_id="INC-009", airport_city="Riga", country="Latvia", category="lost",
                    severity="low", needs_human=False, summary_en="x")
