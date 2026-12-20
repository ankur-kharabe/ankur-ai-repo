"""Run with:  python -m pytest day02 -q   (no network needed)"""
import os
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

os.environ["LLM_PROVIDER"] = "mock"
sys.argv.append("--mock")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_extractor as ev  # noqa: E402
import extractor  # noqa: E402


def test_any_of_list_in_gold():
    assert ev.field_ok("W61883", ["FR2911", "W61883", None])
    assert ev.field_ok(None, ["FR2911", "W61883", None])
    assert not ev.field_ok("BT341", ["FR2911", "W61883", None])


def test_v1_scores_55_of_60_and_fails_gate():
    metrics, money = ev.run("v1")
    assert metrics["correct"] == 55 and metrics["high_recall"] == 1.0
    assert round(metrics["high_precision"], 2) == 0.67 and metrics["retried"] == 1


def test_v2_passes_gate():
    metrics, money = ev.run("v2")
    assert metrics["overall"] >= ev.GATE["overall"] and metrics["high_recall"] == 1.0


def test_business_rule_rejects_security_low():
    with pytest.raises(ValidationError):
        extractor.Incident(incident_id="INC-099", airport_city="Riga", country="LV", category="security",
                           severity="low", needs_human=False, summary_en="x")


def test_business_rule_rejects_high_without_human():
    with pytest.raises(ValidationError):
        extractor.Incident(incident_id="INC-098", airport_city="Riga", country="LV", category="lost",
                           severity="high", needs_human=False, summary_en="x")
