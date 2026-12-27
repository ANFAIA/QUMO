"""Native Mojo multi-agent workflow runner (`qumo-agent workflow list|show|run`).

Composes QUMO's registered agents into repeatable, auditable workflows with zero
Python at run time while enforcing the exact same safety boundaries as
`agents/qumo_agents/workflows.py`:
- no workflow commits, pushes, opens PRs, or submits to real quantum hardware;
- every handoff from a stage whose delegation closure reaches web fetch into a
  stage whose closure reaches code execution is wrapped with `untrusted_wrap`.
"""

from std.sys import stderr

from qumo.core.json import JsonWriter, parse_json
from qumo.ai.mcp import LineReader

from qumo_agent.app.env import AppOptions, make_shared, run_agent_once, shutdown_shared
from qumo_agent.core.guard_rules import MAX_REPORT_CHARS
from qumo_agent.harness.untrusted import untrusted_wrap
from qumo_agent.native.rand import uuid4_hex
from qumo_agent.tools.config import Modules, Registry
from qumo_agent.util.pyfmt import py_json_dumps


struct WorkflowStep(Copyable, Movable):
    var stage: String
    var agent: String
    var purpose: String
    var prompt: String
    var module: String

    def __init__(out self, stage: String, agent: String, purpose: String, prompt: String, module: String):
        self.stage = stage
        self.agent = agent
        self.purpose = purpose
        self.prompt = prompt
        self.module = module


struct WorkflowMeta(Copyable, Movable):
    var name: String
    var category: String
    var summary: String

    def __init__(out self, name: String, category: String, summary: String):
        self.name = name
        self.category = category
        self.summary = summary


def workflow_catalog() -> List[WorkflowMeta]:
    var out = List[WorkflowMeta]()
    out.append(WorkflowMeta("feature", "feature",
        "Add a new feature from a manual spec or GitHub issue (sandbox implementation + independent review)."))
    out.append(WorkflowMeta("improve", "improve",
        "Improve a QUMO component for performance, quality, readability, or security (audit -> sandbox -> sign-off)."))
    out.append(WorkflowMeta("research", "research",
        "Manual component research across IR, compiler, orchestration, algorithms, QEC, or heterogeneous computing."))
    out.append(WorkflowMeta("paper-to-code", "research",
        "Reproduce a research paper as a runnable, machine-checked QUMO example with independent review."))
    out.append(WorkflowMeta("migrate", "migrate",
        "Migrate a quantum program between SDKs and verify QUMO-side outputs via MCP."))
    out.append(WorkflowMeta("full-cycle", "feature",
        "End-to-end research -> sandbox implementation -> independent review pipeline for a component."))
    return out^


def _has(xs: List[String], val: String) -> Bool:
    for x in xs:
        if x == val:
            return True
    return False


def _resolve_area(area: String, module: String) raises -> Tuple[String, String]:
    if area.byte_length() > 0:
        if area == "ir":
            return ("ir-research", module if module.byte_length() > 0 else "ir")
        if area == "compiler":
            return ("compiler-research", module if module.byte_length() > 0 else "compiler")
        if area == "orchestration":
            return ("heterogeneous-research", module if module.byte_length() > 0 else "exec")
        if area == "algorithms":
            return ("algorithm-research", module if module.byte_length() > 0 else "algorithms")
        if area == "qec":
            return ("qec-research", module if module.byte_length() > 0 else "qec")
        if area == "heterogeneous":
            return ("heterogeneous-research", module if module.byte_length() > 0 else "gpu")
        raise Error("usage: unknown research area '" + area
                    + "'; choose one of ir, compiler, orchestration, algorithms, qec, heterogeneous")
    if module.byte_length() > 0:
        if module == "ir" or module == "ai":
            return ("ir-research", module)
        if module == "compiler":
            return ("compiler-research", module)
        if module == "qec" or module == "ft":
            return ("qec-research", module)
        if module == "exec" or module == "gpu" or module == "sim":
            return ("heterogeneous-research", module)
        return ("algorithm-research", module)
    return ("algorithm-research", "algorithms")


def build_workflow_steps(
    name: String, task: String, module: String, area: String, focus: String
) raises -> List[WorkflowStep]:
    var out = List[WorkflowStep]()
    if name == "feature":
        out.append(WorkflowStep(
            "implement", "feature-builder",
            "Implement the feature in a sandbox branch with tests and oracle checks",
            "Implement the following feature specification or issue in a sandbox branch:\n\n"
            + task + "\n\nFollow QUMO's Mojo dialect, package layering, and independent-oracle testing rules.",
            module,
        ))
        out.append(WorkflowStep(
            "review", "code-review",
            "Independent model review of correctness, performance, readability, and security",
            "Independently review the feature implementation produced in the previous stage "
            + "for the following request:\n\n" + task
            + "\n\nCheck correctness, layering, error codes, security, and test coverage.",
            module,
        ))
        return out^

    if name == "improve":
        var f = focus if focus.byte_length() > 0 else String("quality")
        if f != "performance" and f != "quality" and f != "readability" and f != "security":
            raise Error("usage: unknown improve focus '" + f
                        + "'; choose one of performance, quality, readability, security")
        out.append(WorkflowStep(
            "audit", "code-review",
            "Baseline " + f + " audit of the target component",
            "Perform a baseline " + f + " audit for:\n\n" + task
            + "\n\nReturn a prioritized list of concrete file:line findings and measurable targets.",
            module,
        ))
        out.append(WorkflowStep(
            "improve", "component-improver",
            "Apply scoped " + f + " improvements in a sandbox branch with baseline/after checks",
            "Focus: " + f + "\n\nApply scoped, correctness-preserving improvements in a sandbox branch for:\n\n"
            + task + "\n\nUse the baseline audit findings, record before/after checks, and preserve QUMO invariants.",
            module,
        ))
        out.append(WorkflowStep(
            "signoff", "code-review",
            "Independent sign-off review on the improved sandbox branch",
            "Review the " + f + " improvements from the previous stage for:\n\n" + task
            + "\n\nVerify every claim against the diff and checks, and report blocking vs non-blocking items.",
            module,
        ))
        return out^

    if name == "research":
        var am = _resolve_area(area, module)
        var specialist = am[0]
        var mod = am[1]
        out.append(WorkflowStep(
            "watch", "research-watch",
            "Scan recent papers and SDK releases in the target area",
            "Survey recent papers and alternative SDK updates relevant to:\n\n" + task
            + "\n\nReturn concrete citations, release notes, and candidate techniques.",
            mod,
        ))
        out.append(WorkflowStep(
            "deep-dive", specialist,
            "Evaluate candidate methods against QUMO's " + mod + " baseline via MCP",
            "Using the scan findings as leads, evaluate the most promising methods against "
            + "QUMO's current implementation and MCP baseline for:\n\n" + task
            + "\n\nRank concrete, hardware-neutral proposals with trade-offs and test plans.",
            mod,
        ))
        return out^

    if name == "paper-to-code":
        var am = _resolve_area(area, module)
        var specialist = am[0]
        var mod = am[1]
        out.append(WorkflowStep(
            "extract", specialist,
            "Fetch the paper and extract equations, small-instance targets, and scope limits",
            "Extract the exact equations, parameters, small-instance numerical targets, and "
            + "explicit non-reproducible scope from the paper requested below:\n\n" + task,
            mod,
        ))
        out.append(WorkflowStep(
            "implement", "paper-to-code",
            "Implement a runnable, machine-checked example in examples/ inside a sandbox branch",
            "Turn the extracted paper specification into a clean, runnable, CheckLog-verified "
            + "QUMO example under examples/ in a sandbox branch for:\n\n" + task
            + "\n\nInclude an independent analytic or reference check and explicit 'Not reproduced' disclosures.",
            mod,
        ))
        out.append(WorkflowStep(
            "review", "code-review",
            "Independent audit of numerical checks, tolerances, attribution, and disclosures",
            "Independently review the paper-to-code example produced in the previous stage for:\n\n"
            + task + "\n\nVerify numerical claims, tolerances, and honest scope disclosures.",
            mod,
        ))
        return out^

    if name == "migrate":
        out.append(WorkflowStep(
            "translate", "sdk-migration",
            "Migrate the program with SDK packs, limitation table, and equivalence script",
            "Migrate the following program with explicit mapped/approximated/not_migrated "
            + "entries and a runnable equivalence check script:\n\n" + task,
            module,
        ))
        out.append(WorkflowStep(
            "verify", "execution",
            "Verify the migrated QUMO circuit via MCP simulation/transpilation",
            "Validate and run the migrated QUMO circuit from the previous stage via MCP with "
            + "explicit seeds to confirm numerical outputs for:\n\n" + task,
            module,
        ))
        return out^

    if name == "full-cycle":
        var am = _resolve_area(area, module)
        var specialist = am[0]
        var mod = am[1]
        out.append(WorkflowStep(
            "research", specialist,
            "Research the topic and produce a ranked design proposal with QUMO baselines",
            "Research and propose the strongest hardware-neutral design for:\n\n" + task,
            mod,
        ))
        out.append(WorkflowStep(
            "build", "feature-builder",
            "Implement the top proposal in a sandbox branch with tests",
            "Implement the highest-ranked proposal from the research stage in a sandbox branch for:\n\n"
            + task + "\n\nVerify with focused tests and independent oracles.",
            mod,
        ))
        out.append(WorkflowStep(
            "review", "code-review",
            "Independent review of the sandbox branch",
            "Perform an independent review of the sandbox implementation for:\n\n" + task,
            mod,
        ))
        return out^

    raise Error("usage: unknown workflow '" + name
                + "'; choose one of feature, improve, research, paper-to-code, migrate, full-cycle")


def _agent_reach(registry: Registry, start: String) raises -> Tuple[Bool, Bool]:
    """(reaches_web, reaches_exec) across `start`'s delegation closure."""
    var seen = List[String]()
    var stack = List[String]()
    stack.append(start)
    var web = False
    var exec_ = False
    while len(stack) > 0:
        var cur = stack.pop()
        if _has(seen, cur):
            continue
        seen.append(cur)
        var spec = registry.get(cur)
        for g in spec.tool_groups:
            if g == "research":
                web = True
            if g == "check" or g == "sandbox":
                exec_ = True
        for sub in spec.subagents:
            stack.append(sub)
    return (web, exec_)


def handoff_needs_wrap(registry: Registry, prev_agent: String, next_agent: String) raises -> Bool:
    """True when passing prev_agent's output to next_agent crosses the web -> exec boundary."""
    var r_prev = _agent_reach(registry, prev_agent)
    var r_next = _agent_reach(registry, next_agent)
    return r_prev[0] and r_next[1]


def _pad_right(s: String, width: Int) -> String:
    var out = s
    while out.byte_length() < width:
        out += " "
    return out^


def _plan_json(
    registry: Registry, name: String, steps: List[WorkflowStep], model_override: String, include_prompt: Bool
) raises -> String:
    var w = JsonWriter()
    w.begin_object()
    w.kv_string("workflow", name)
    w.key("steps")
    w.begin_array()
    var prev_agent = String()
    for i in range(len(steps)):
        var s = steps[i].copy()
        var spec = registry.get(s.agent)
        var model = registry.model_for(s.agent, model_override)
        var wrapped = prev_agent.byte_length() > 0 and handoff_needs_wrap(registry, prev_agent, s.agent)
        w.begin_object()
        w.kv_int("step", i + 1)
        w.kv_string("stage", s.stage)
        w.kv_string("agent", s.agent)
        if s.module.byte_length() > 0:
            w.kv_string("module", s.module)
        else:
            w.kv_null("module")
        w.kv_string("model", model)
        w.kv_string("purpose", s.purpose)
        w.kv_bool("writes_code", spec.writes_code)
        w.kv_bool("untrusted_handoff_wrap", wrapped)
        if include_prompt:
            w.kv_string("prompt", s.prompt)
        w.end_object()
        prev_agent = s.agent
    w.end_array()
    w.end_object()
    return py_json_dumps(parse_json(w.finish()), True, 1)


def run_workflow_command(
    opts: AppOptions,
    positional: List[String],
    module: String,
    area: String,
    focus: String,
    model_override: String,
    dry_run: Bool,
    as_json: Bool,
) raises -> Int:
    if len(positional) < 1:
        raise Error("usage: workflow needs a subcommand (list, show, run)")
    var sub = positional[0]
    if sub == "list":
        if len(positional) != 1:
            raise Error("usage: workflow list takes no argument")
        var cat = workflow_catalog()
        if as_json:
            var w = JsonWriter()
            w.begin_object()
            w.key("workflows")
            w.begin_array()
            for item in cat:
                w.begin_object()
                w.kv_string("name", item.name)
                w.kv_string("category", item.category)
                w.kv_string("summary", item.summary)
                w.end_object()
            w.end_array()
            w.kv_string_list("research_areas", ["ir", "compiler", "orchestration", "algorithms", "qec", "heterogeneous"])
            w.kv_string_list("improve_focuses", ["performance", "quality", "readability", "security"])
            w.end_object()
            print(py_json_dumps(parse_json(w.finish()), True, 1))
            return 0
        print(_pad_right("workflow", 16) + " " + _pad_right("category", 10) + " does")
        for item in cat:
            print(_pad_right(item.name, 16) + " " + _pad_right(item.category, 10) + " " + item.summary)
        print("\nresearch areas: ir, compiler, orchestration, algorithms, qec, heterogeneous")
        print("improve focuses: performance, quality, readability, security")
        return 0

    var registry = Registry(opts.root)
    var mods = Modules(opts.root)
    if module.byte_length() > 0:
        _ = mods.get(module)

    if sub == "show":
        if len(positional) != 2:
            raise Error("usage: workflow show needs NAME")
        var steps = build_workflow_steps(positional[1], "<task>", module, area, focus)
        print(_plan_json(registry, positional[1], steps, model_override, False))
        return 0

    if sub == "run":
        if len(positional) != 3:
            raise Error("usage: workflow run needs NAME and TASK")
        var name = positional[1]
        var task = positional[2]
        if task == "-":
            var reader = LineReader(0)
            task = reader.read_all()
        if task.strip().byte_length() == 0:
            raise Error("usage: the task is empty")
        var steps = build_workflow_steps(name, task, module, area, focus)
        if dry_run:
            print(_plan_json(registry, name, steps, model_override, True))
            return 0
        var prev_output = String()
        var prev_agent = String()
        for i in range(len(steps)):
            var s = steps[i].copy()
            var step_prompt = s.prompt
            if s.module.byte_length() > 0:
                var next_prompt = mods.task_prefix(s.module) + step_prompt
                step_prompt = next_prompt^
            if prev_output.byte_length() > 0:
                var handoff = prev_output
                if prev_agent.byte_length() > 0 and handoff_needs_wrap(registry, prev_agent, s.agent):
                    var token = String(uuid4_hex()[byte=0:8])
                    handoff = untrusted_wrap(
                        handoff,
                        "workflow stage " + String(i) + " (" + prev_agent + ")",
                        MAX_REPORT_CHARS,
                        token,
                    )
                step_prompt += "\n\nPrevious stage output (" + prev_agent + "):\n" + handoff
            var shared = make_shared(opts.copy(), s.agent)
            var step_model = shared[].registry.model_for(s.agent, model_override)
            var answer: String
            try:
                var r = run_agent_once(shared, s.agent, step_prompt)
                answer = r.answer
                print("=== Step " + String(i + 1) + " (" + s.stage + " / " + s.agent + ") ===")
                print(answer)
                print()
                print("[qumo-agent workflow] step=" + String(i + 1) + " agent=" + s.agent
                      + " model=" + step_model + " " + String(r.stats), file=stderr)
            except e:
                shutdown_shared(shared)
                raise e^
            shutdown_shared(shared)
            prev_output = answer
            prev_agent = s.agent
        return 0

    raise Error("usage: unknown workflow subcommand '" + sub + "' (expected list, show, run)")
