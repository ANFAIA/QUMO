"""Offline tests for multi-agent workflows and the five new specialist agents."""

from __future__ import annotations

import json

import pytest

from qumo_agents import cli, registry, workflows
from qumo_agents.config import Settings


def test_workflow_catalog_and_validation():
    workflows.validate_workflows()
    assert set(workflows.WORKFLOWS) == {
        "feature", "improve", "research", "paper-to-code", "migrate", "full-cycle",
    }
    assert set(workflows.RESEARCH_AREAS) == {
        "ir", "compiler", "orchestration", "algorithms", "qec", "heterogeneous",
    }
    assert set(workflows.IMPROVE_FOCUSES) == {
        "performance", "quality", "readability", "security",
    }


def test_web_to_exec_handoff_wrapping():
    # Specialist researchers reach web fetch; paper-to-code and feature-builder reach code exec.
    assert workflows.handoff_needs_wrap("algorithm-research", "paper-to-code")
    assert workflows.handoff_needs_wrap("qec-research", "feature-builder")
    assert workflows.handoff_needs_wrap("ir-research", "feature-builder")
    assert workflows.handoff_needs_wrap("heterogeneous-research", "feature-builder")
    # code-review -> component-improver does not cross a web boundary.
    assert not workflows.handoff_needs_wrap("code-review", "component-improver")
    # sdk-migration -> execution does not cross a web -> exec boundary.
    assert not workflows.handoff_needs_wrap("sdk-migration", "execution")


def test_plan_workflow_all_modes():
    s = Settings.load()

    p_feat = workflows.plan_workflow("feature", "Add X gate", s, module="ir")
    assert [step["agent"] for step in p_feat] == ["feature-builder", "code-review"]
    assert p_feat[0]["writes_code"] and not p_feat[1]["writes_code"]
    assert not p_feat[0]["untrusted_handoff_wrap"]

    p_imp = workflows.plan_workflow("improve", "Harden parser", s, module="ir", focus="security")
    assert [step["agent"] for step in p_imp] == ["code-review", "component-improver", "code-review"]
    assert not any(step["untrusted_handoff_wrap"] for step in p_imp)

    p_res = workflows.plan_workflow("research", "HEFT scheduling", s, area="orchestration")
    assert [step["agent"] for step in p_res] == ["research-watch", "heterogeneous-research"]
    assert p_res[1]["module"] == "exec"

    p_p2c = workflows.plan_workflow("paper-to-code", "arXiv:2612.20553", s, area="qec")
    assert [step["agent"] for step in p_p2c] == ["qec-research", "paper-to-code", "code-review"]
    assert p_p2c[1]["untrusted_handoff_wrap"] is True
    assert p_p2c[2]["untrusted_handoff_wrap"] is True  # paper-to-code reaches web via subagents, code-review has check

    p_full = workflows.plan_workflow("full-cycle", "Analog pulse IR", s, area="ir")
    assert [step["agent"] for step in p_full] == ["ir-research", "feature-builder", "code-review"]
    assert p_full[1]["untrusted_handoff_wrap"] is True


def test_workflow_cli_list_show_and_dry_run(capsys):
    assert cli.main(["workflow", "list"]) == 0
    out = capsys.readouterr().out
    for name in workflows.WORKFLOWS:
        assert name in out

    assert cli.main(["workflow", "show", "research", "--area", "heterogeneous"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["workflow"] == "research"
    assert shown["steps"][1]["agent"] == "heterogeneous-research"
    assert shown["steps"][1]["module"] == "gpu"

    assert cli.main(["workflow", "run", "improve", "Speed up SABRE", "--module", "compiler",
                     "--focus", "performance", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["workflow"] == "improve"
    assert [st["agent"] for st in plan["steps"]] == ["code-review", "component-improver", "code-review"]
    assert "Focus: performance" in plan["steps"][1]["prompt"]


def test_workflow_invalid_args():
    s = Settings.load()
    with pytest.raises(ValueError, match="unknown workflow"):
        workflows.get("nope")
    with pytest.raises(ValueError, match="unknown research area"):
        workflows.plan_workflow("research", "x", s, area="nope")
    with pytest.raises(ValueError, match="unknown improve focus"):
        workflows.plan_workflow("improve", "x", s, focus="nope")
