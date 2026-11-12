"""Tests for standardized AveryCorp AuditReport contract in proteusMine."""
from __future__ import annotations

import json

from proteus_mine import AuditReport, run_audit
from proteus_mine.cli import main

REQUIRED_AUDIT_KEYS = {
    "package",
    "version",
    "suite",
    "stage_role",
    "status",
    "verdict",
    "metrics",
    "thresholds",
    "seed",
}


def test_audit_report_contract_and_determinism() -> None:
    rep1 = run_audit(seed=42)
    rep2 = run_audit(seed=42)
    assert isinstance(rep1, AuditReport)
    assert rep1 == rep2
    assert rep1.package == "proteus-mine"
    assert rep1.suite == "Suite II: Scientific Identifiability & Null-Audit Suite"
    assert rep1.status == "PASS"
    assert "TOST_NON_SUPERIORITY_CONFIRMED" in rep1.verdict

    parsed = json.loads(rep1.to_json())
    assert set(parsed.keys()) == REQUIRED_AUDIT_KEYS
    assert parsed["seed"] == 42
    assert parsed["metrics"]["controls_sha256_valid"] is True
    assert parsed["metrics"]["tost_pooled_p_non_superiority"] <= 0.05
    assert parsed["metrics"]["tost_dark_tail_p_non_superiority"] <= 0.05
    assert "proteus-mine" in rep1.summary_line()


def test_cli_audit_and_demo_json(capsys) -> None:
    rc_audit = main(["audit", "--seed", "42", "--json"])
    assert rc_audit == 0
    out_audit = json.loads(capsys.readouterr().out)
    assert set(out_audit.keys()) == REQUIRED_AUDIT_KEYS
    assert out_audit["package"] == "proteus-mine"

    rc_demo = main(["demo", "--seed", "42", "--json"])
    assert rc_demo == 0
    out_demo = json.loads(capsys.readouterr().out)
    assert set(out_demo.keys()) == REQUIRED_AUDIT_KEYS
