"""Tests for the native Mojo workflow runner (`qumo-agent workflow list|show|run`)."""

from std.testing import assert_equal, assert_false, assert_true

from qumo.core.json import parse_json

from qumo_agent.app.testing import app_env, run_app
from qumo_agent.app.workflow import build_workflow_steps, handoff_needs_wrap
from qumo_agent.tools.config import Registry


def test_handoff_wrap_rules() raises:
    var r = Registry(".")
    assert_true(handoff_needs_wrap(r, "algorithm-research", "paper-to-code"))
    assert_true(handoff_needs_wrap(r, "qec-research", "feature-builder"))
    assert_true(handoff_needs_wrap(r, "ir-research", "feature-builder"))
    assert_true(handoff_needs_wrap(r, "heterogeneous-research", "feature-builder"))
    assert_false(handoff_needs_wrap(r, "code-review", "component-improver"))
    assert_false(handoff_needs_wrap(r, "sdk-migration", "execution"))


def test_build_steps_all_workflows() raises:
    var s_feat = build_workflow_steps("feature", "Add gate", "ir", "", "")
    assert_equal(len(s_feat), 2)
    assert_equal(s_feat[0].agent, "feature-builder")
    assert_equal(s_feat[1].agent, "code-review")

    var s_imp = build_workflow_steps("improve", "Harden QASM", "ir", "", "security")
    assert_equal(len(s_imp), 3)
    assert_equal(s_imp[0].agent, "code-review")
    assert_equal(s_imp[1].agent, "component-improver")
    assert_equal(s_imp[2].agent, "code-review")

    var s_res = build_workflow_steps("research", "HEFT", "", "orchestration", "")
    assert_equal(len(s_res), 2)
    assert_equal(s_res[0].agent, "research-watch")
    assert_equal(s_res[1].agent, "heterogeneous-research")
    assert_equal(s_res[1].module, "exec")

    var s_p2c = build_workflow_steps("paper-to-code", "arXiv:2612.20553", "", "qec", "")
    assert_equal(len(s_p2c), 3)
    assert_equal(s_p2c[0].agent, "qec-research")
    assert_equal(s_p2c[1].agent, "paper-to-code")
    assert_equal(s_p2c[2].agent, "code-review")


def test_cli_workflow_list_show_and_dry_run() raises:
    var none = List[String]()
    var r = run_app(["workflow", "list", "--json"], app_env(none), "", 20000)
    assert_equal(r.exit_code, 0, r.stderr)
    var doc = parse_json(r.stdout)
    assert_equal(len(doc.get("workflows")), 6)
    assert_equal(len(doc.get("research_areas")), 6)
    assert_equal(len(doc.get("improve_focuses")), 4)

    r = run_app(["workflow", "show", "research", "--area", "heterogeneous"], app_env(none), "", 20000)
    assert_equal(r.exit_code, 0, r.stderr)
    var shown = parse_json(r.stdout)
    assert_equal(shown.get_string("workflow", ""), "research")
    assert_equal(shown.get("steps").at(1).get_string("agent", ""), "heterogeneous-research")
    assert_equal(shown.get("steps").at(1).get_string("module", ""), "gpu")

    r = run_app(
        ["workflow", "run", "paper-to-code", "arXiv:2612.20553", "--area", "qec", "--dry-run"],
        app_env(none), "", 20000,
    )
    assert_equal(r.exit_code, 0, r.stderr)
    var plan = parse_json(r.stdout)
    assert_equal(plan.get_string("workflow", ""), "paper-to-code")
    assert_equal(len(plan.get("steps")), 3)
    assert_true(plan.get("steps").at(1).get_bool("untrusted_handoff_wrap", False))

    r = run_app(["workflow", "run", "nope", "task", "--dry-run"], app_env(none), "", 20000)
    assert_equal(r.exit_code, 2)


def main() raises:
    test_handoff_wrap_rules()
    test_build_steps_all_workflows()
    test_cli_workflow_list_show_and_dry_run()
    print("test_app_workflow OK")
