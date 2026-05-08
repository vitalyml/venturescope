from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE = PROJECT_ROOT / ".sisyphus/evidence/current-logging-baseline.md"


def _source(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def test_current_payload_sensitive_call_sites_remain_in_source() -> None:
    """Guard Task 1 baseline against accidental weakening while facade is added later."""
    manager = _source("src/venturescope/conversation/manager.py")
    planner = _source("src/venturescope/planner/agent.py")
    router_dialog = _source("src/venturescope/router/dialog.py")
    classifier = _source("src/venturescope/router/classifier.py")
    graph = _source("src/venturescope/conversation/graph.py")

    assert "logger.info(" in manager
    assert '"conversation_id": str(conversation_id)' in manager
    assert '"message_id": str(message_id)' in manager
    assert '"turn_status": "processing"' in manager
    assert '"error_class": error_class' in manager

    assert "planner structured-output failure" in planner
    assert "merge_evidence failed for %s: %s" in planner
    assert "validate ✓ %s = %s %s (conf=%s, src=%s)" in planner

    assert "router asked question" in router_dialog
    assert "option_count=len(question.options)" in router_dialog
    assert "question.model_dump()" not in router_dialog
    assert "router final profiles: {}" in router_dialog
    assert "[p.model_dump() for p in result.selected_profiles]" in router_dialog
    assert "router user answer recorded" in router_dialog
    assert "answer.model_dump()" not in router_dialog

    assert "router classifier distribution: {}" in classifier
    assert "distribution" in classifier

    assert "router rationale: profile={} confidence={}" in graph


def test_baseline_artifact_lists_payload_fields_to_preserve() -> None:
    if not BASELINE.exists():
        pytest.skip("logging baseline artifact is not present in this checkout")
    baseline = BASELINE.read_text(encoding="utf-8")

    assert "`conversation_id`, `message_id`, `seq`, `turn_status`" in baseline
    assert "`conversation_id`, `message_id`, `turn_status`, `error_class`" in baseline
    assert "`target_field`, evidence value, unit, confidence" in baseline
    assert "`question_kind`, option count, `allow_free_text`" in baseline
    assert "`ProfileMatch.model_dump()` fields: `profile_name`, `probability`" in baseline
    assert "profile probability distribution" in baseline
