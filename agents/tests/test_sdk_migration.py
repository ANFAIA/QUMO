"""Offline tests for the sdk-migration agent, knowledge packs, and equivalence checkers (Issue #226)."""

from __future__ import annotations

import cmath
import math

import pytest

from qumo_agents import migration_eval, registry
from qumo_agents.config import AGENTS_DIR, Settings


def test_sdk_migration_agent_registered_and_safe():
    spec = registry.get("sdk-migration")
    assert spec.tool_groups == ("read", "report")
    assert not spec.writes_code
    assert spec.uses_mcp
    assert "qumo_convert" in spec.mcp_tools
    assert "qumo_validate_qasm" in spec.mcp_tools
    assert "qumo_statevector" in spec.mcp_tools
    assert "qumo_expectation" in spec.mcp_tools
    assert "sdk-migration" in registry.get("orchestrator").subagents
    # Must not introduce an undeclared web->exec path.
    assert "sdk-migration" not in registry.get("orchestrator").untrusted_subagents
    registry.check_web_exec()
    assert "/" in Settings.load().model_for("sdk-migration")


def test_sdk_knowledge_packs_exist_and_cover_conventions():
    pack_dir = AGENTS_DIR / "prompts" / "sdk_packs"
    for sdk in ("qiskit", "cirq", "pennylane", "braket"):
        pack = pack_dir / f"{sdk}.md"
        assert pack.is_file(), f"missing SDK pack: {pack}"
        text = pack.read_text(encoding="utf-8")
        assert "Conventions" in text
        assert "API mapping" in text
        assert "not_migrated" in text


def test_phase1_migration_cases_cover_all_required_categories():
    cats = {c.category for c in migration_eval.MIGRATION_CASES}
    assert {"static", "parameterized", "noisy", "mid_circuit", "unmappable"} <= cats
    sdks = {c.source_sdk for c in migration_eval.MIGRATION_CASES}
    assert {"qiskit", "cirq"} <= sdks
    for sdk in ("qiskit", "cirq"):
        sdk_cats = {c.category for c in migration_eval.MIGRATION_CASES if c.source_sdk == sdk}
        assert {"static", "parameterized", "noisy", "mid_circuit", "unmappable"} <= sdk_cats


def test_statevector_equiv_handles_global_phase_and_cirq_bit_order():
    # |00> + i|01> (LSB: index 0 and 1)
    sv_qumo = [1 / math.sqrt(2), 1j / math.sqrt(2), 0.0, 0.0]
    # Multiply by a global phase e^{i*0.42}
    phase = cmath.exp(0.42j)
    sv_phased = [x * phase for x in sv_qumo]
    ok, diff = migration_eval.statevector_equiv(sv_qumo, sv_phased)
    assert ok and diff < 1e-12

    # Same state in Cirq MSB order: |01>_LSB is |10>_MSB (index 2)
    sv_cirq = [1 / math.sqrt(2), 0.0, 1j / math.sqrt(2), 0.0]
    ok_wrong, _ = migration_eval.statevector_equiv(sv_qumo, sv_cirq, reverse_b=False)
    assert not ok_wrong
    ok_rev, diff_rev = migration_eval.statevector_equiv(sv_qumo, sv_cirq, reverse_b=True)
    assert ok_rev and diff_rev < 1e-12


def test_expectation_and_counts_tvd_equiv():
    ok, diff = migration_eval.expectation_equiv(0.9553365, 0.9553364, atol=1e-6)
    assert ok and diff < 1e-6
    ok_bad, _ = migration_eval.expectation_equiv(0.95, 0.80, atol=1e-3)
    assert not ok_bad

    # QUMO LSB ("01": q1=0, q0=1) vs Cirq MSB ("10": q0=1, q1=0)
    c_qumo = {"00": 490, "01": 510}
    c_cirq = {"00": 495, "10": 505}
    ok_no_rev, _ = migration_eval.counts_tvd_equiv(c_qumo, c_cirq, max_tvd=0.05, reverse_b=False)
    assert not ok_no_rev
    ok_rev, tvd = migration_eval.counts_tvd_equiv(c_qumo, c_cirq, max_tvd=0.05, reverse_b=True)
    assert ok_rev and tvd == pytest.approx(0.005)


def test_unmappable_report_and_eval_table():
    assert migration_eval.check_unmappable_reported(
        "Item `defcal` pulse schedule is marked `not_migrated`.", ("defcal", "pulse")
    )
    assert not migration_eval.check_unmappable_reported("Migrated cleanly!", ("defcal",))

    table = migration_eval.format_eval_report([
        migration_eval.EvalResult("qiskit_static_bell", "qiskit", "claude-sonnet", True),
        migration_eval.EvalResult("qiskit_noisy", "qiskit", "claude-sonnet", False),
        migration_eval.EvalResult("cirq_static_bell", "cirq", "claude-sonnet", True),
    ])
    assert "| qiskit | claude-sonnet | 1 | 2 | 50.0% |" in table
    assert "| cirq | claude-sonnet | 1 | 1 | 100.0% |" in table
