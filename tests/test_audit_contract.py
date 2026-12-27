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


def test_cli_demo_json_honours_json_out(tmp_path, capsys) -> None:
    out_path = tmp_path / "out.json"
    rc = main(["demo", "--seed", "42", "--json", "--json-out", str(out_path)])
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert out_path.exists()
    assert json.loads(out_path.read_text(encoding="utf-8")) == stdout_payload


def test_cli_demo_text_fails_on_invalid_manifest(monkeypatch, capsys) -> None:
    import proteus_mine.cli as cli

    real_check = cli.verify_controls_manifest

    def invalid_check():
        result = dict(real_check())
        result["valid"] = False
        return result

    monkeypatch.setattr(cli, "verify_controls_manifest", invalid_check)
    rc = main(["demo", "--seed", "42"])
    assert rc == 1
    assert "valid=False" in capsys.readouterr().out
