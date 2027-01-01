"""Declarative multi-agent workflows built on top of QUMO's registered agents.

Each workflow composes existing agents in `qumo_agents.registry` into repeatable,
auditable stages while preserving QUMO's safety boundaries:
- no workflow commits, pushes, opens PRs, or submits to real quantum hardware;
- every handoff from a web-reaching stage into a code-executing stage is wrapped
  with `untrusted.wrap(...)` so web-derived text is always treated as data.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable

from qumo_agents import modules, registry, untrusted
from qumo_agents.config import API_BACKENDS, Settings

IMPROVE_FOCUSES: tuple[str, ...] = ("performance", "quality", "readability", "security")

# Research area -> (specialist agent name, default QUMO module name)
RESEARCH_AREAS: dict[str, tuple[str, str]] = {
    "ir": ("ir-research", "ir"),
    "compiler": ("compiler-research", "compiler"),
    "orchestration": ("heterogeneous-research", "exec"),
    "algorithms": ("algorithm-research", "algorithms"),
    "qec": ("qec-research", "qec"),
    "heterogeneous": ("heterogeneous-research", "gpu"),
}


@dataclass(frozen=True)
class WorkflowStep:
    stage: str
    agent: str
    purpose: str
    prompt_template: str
    module: str | None = None


@dataclass(frozen=True)
class WorkflowSpec:
    name: str
    summary: str
    category: str  # feature | improve | research | migrate
    builder: Callable[[str, str | None, str | None, str | None], tuple[WorkflowStep, ...]]


def _resolve_area(area: str | None, module: str | None) -> tuple[str, str]:
    if area:
        if area not in RESEARCH_AREAS:
            raise ValueError(f"unknown research area {area!r}; choose one of {', '.join(RESEARCH_AREAS)}")
        agent, default_mod = RESEARCH_AREAS[area]
        return agent, module or default_mod
    if module:
        by_mod = {
            "ir": "ir-research",
            "compiler": "compiler-research",
            "algorithms": "algorithm-research",
            "qec": "qec-research",
            "ft": "qec-research",
            "exec": "heterogeneous-research",
            "gpu": "heterogeneous-research",
            "sim": "heterogeneous-research",
            "ai": "ir-research",
        }
        return by_mod.get(module, "algorithm-research"), module
    return "algorithm-research", "algorithms"


def _build_feature(task: str, module: str | None, _area: str | None, _focus: str | None) -> tuple[WorkflowStep, ...]:
    return (
        WorkflowStep(
            stage="implement",
            agent="feature-builder",
            purpose="Implement the feature in a sandbox branch with tests and oracle checks",
            prompt_template=(
                "Implement the following feature specification or issue in a sandbox branch:\n\n"
                "{task}\n\n"
                "Follow QUMO's Mojo dialect, package layering, and independent-oracle testing rules."
            ),
            module=module,
        ),
        WorkflowStep(
            stage="review",
            agent="code-review",
            purpose="Independent model review of correctness, performance, readability, and security",
            prompt_template=(
                "Independently review the feature implementation produced in the previous stage "
                "for the following request:\n\n{task}\n\n"
                "Check correctness, layering, error codes, security, and test coverage."
            ),
            module=module,
        ),
    )


def _build_improve(task: str, module: str | None, _area: str | None, focus: str | None) -> tuple[WorkflowStep, ...]:
    chosen_focus = focus or "quality"
    if chosen_focus not in IMPROVE_FOCUSES:
        raise ValueError(f"unknown improve focus {chosen_focus!r}; choose one of {', '.join(IMPROVE_FOCUSES)}")
    return (
        WorkflowStep(
            stage="audit",
            agent="code-review",
            purpose=f"Baseline {chosen_focus} audit of the target component",
            prompt_template=(
                f"Perform a baseline {chosen_focus} audit for:\n\n{{task}}\n\n"
                "Return a prioritized list of concrete file:line findings and measurable targets."
            ),
            module=module,
        ),
        WorkflowStep(
            stage="improve",
            agent="component-improver",
            purpose=f"Apply scoped {chosen_focus} improvements in a sandbox branch with baseline/after checks",
            prompt_template=(
                f"Focus: {chosen_focus}\n\n"
                "Apply scoped, correctness-preserving improvements in a sandbox branch for:\n\n{task}\n\n"
                "Use the baseline audit findings, record before/after checks, and preserve QUMO invariants."
            ),
            module=module,
        ),
        WorkflowStep(
            stage="signoff",
            agent="code-review",
            purpose="Independent sign-off review on the improved sandbox branch",
            prompt_template=(
                f"Review the {chosen_focus} improvements from the previous stage for:\n\n{{task}}\n\n"
                "Verify every claim against the diff and checks, and report blocking vs non-blocking items."
            ),
            module=module,
        ),
    )


def _build_research(task: str, module: str | None, area: str | None, _focus: str | None) -> tuple[WorkflowStep, ...]:
    specialist, mod = _resolve_area(area, module)
    return (
        WorkflowStep(
            stage="watch",
            agent="research-watch",
            purpose="Scan recent papers and SDK releases in the target area",
            prompt_template=(
                "Survey recent papers and alternative SDK updates relevant to:\n\n{task}\n\n"
                "Return concrete citations, release notes, and candidate techniques."
            ),
            module=mod,
        ),
        WorkflowStep(
            stage="deep-dive",
            agent=specialist,
            purpose=f"Evaluate candidate methods against QUMO's {mod} baseline via MCP",
            prompt_template=(
                "Using the scan findings as leads, evaluate the most promising methods against "
                "QUMO's current implementation and MCP baseline for:\n\n{task}\n\n"
                "Rank concrete, hardware-neutral proposals with trade-offs and test plans."
            ),
            module=mod,
        ),
    )


def _build_paper_to_code(task: str, module: str | None, area: str | None, _focus: str | None) -> tuple[WorkflowStep, ...]:
    specialist, mod = _resolve_area(area, module)
    return (
        WorkflowStep(
            stage="extract",
            agent=specialist,
            purpose="Fetch the paper and extract equations, small-instance targets, and scope limits",
            prompt_template=(
                "Extract the exact equations, parameters, small-instance numerical targets, and "
                "explicit non-reproducible scope from the paper requested below:\n\n{task}"
            ),
            module=mod,
        ),
        WorkflowStep(
            stage="implement",
            agent="paper-to-code",
            purpose="Implement a runnable, machine-checked example in examples/ inside a sandbox branch",
            prompt_template=(
                "Turn the extracted paper specification into a clean, runnable, CheckLog-verified "
                "QUMO example under examples/ in a sandbox branch for:\n\n{task}\n\n"
                "Include an independent analytic or reference check and explicit 'Not reproduced' disclosures."
            ),
            module=mod,
        ),
        WorkflowStep(
            stage="review",
            agent="code-review",
            purpose="Independent audit of numerical checks, tolerances, attribution, and disclosures",
            prompt_template=(
                "Independently review the paper-to-code example produced in the previous stage "
                "for:\n\n{task}\n\nVerify numerical claims, tolerances, and honest scope disclosures."
            ),
            module=mod,
        ),
    )


def _build_migrate(task: str, module: str | None, _area: str | None, _focus: str | None) -> tuple[WorkflowStep, ...]:
    return (
        WorkflowStep(
            stage="translate",
            agent="sdk-migration",
            purpose="Migrate the program with SDK packs, limitation table, and equivalence script",
            prompt_template=(
                "Migrate the following program with explicit mapped/approximated/not_migrated "
                "entries and a runnable equivalence check script:\n\n{task}"
            ),
            module=module,
        ),
        WorkflowStep(
            stage="verify",
            agent="execution",
            purpose="Verify the migrated QUMO circuit via MCP simulation/transpilation",
            prompt_template=(
                "Validate and run the migrated QUMO circuit from the previous stage via MCP with "
                "explicit seeds to confirm numerical outputs for:\n\n{task}"
            ),
            module=module,
        ),
    )


def _build_full_cycle(task: str, module: str | None, area: str | None, _focus: str | None) -> tuple[WorkflowStep, ...]:
    specialist, mod = _resolve_area(area, module)
    return (
        WorkflowStep(
            stage="research",
            agent=specialist,
            purpose="Research the topic and produce a ranked design proposal with QUMO baselines",
            prompt_template=(
                "Research and propose the strongest hardware-neutral design for:\n\n{task}"
            ),
            module=mod,
        ),
        WorkflowStep(
            stage="build",
            agent="feature-builder",
            purpose="Implement the top proposal in a sandbox branch with tests",
            prompt_template=(
                "Implement the highest-ranked proposal from the research stage in a sandbox branch "
                "for:\n\n{task}\n\nVerify with focused tests and independent oracles."
            ),
            module=mod,
        ),
        WorkflowStep(
            stage="review",
            agent="code-review",
            purpose="Independent review of the sandbox branch",
            prompt_template=(
                "Perform an independent review of the sandbox implementation for:\n\n{task}"
            ),
            module=mod,
        ),
    )


WORKFLOWS: dict[str, WorkflowSpec] = {w.name: w for w in [
    WorkflowSpec(
        "feature",
        "Add a new feature from a manual spec or GitHub issue (sandbox implementation + independent review).",
        "feature",
        _build_feature,
    ),
    WorkflowSpec(
        "improve",
        "Improve a QUMO component for performance, quality, readability, or security (audit -> sandbox -> sign-off).",
        "improve",
        _build_improve,
    ),
    WorkflowSpec(
        "research",
        "Manual component research across IR, compiler, orchestration, algorithms, QEC, or heterogeneous computing.",
        "research",
        _build_research,
    ),
    WorkflowSpec(
        "paper-to-code",
        "Reproduce a research paper as a runnable, machine-checked QUMO example with independent review.",
        "research",
        _build_paper_to_code,
    ),
    WorkflowSpec(
        "migrate",
        "Migrate a quantum program between SDKs and verify QUMO-side outputs via MCP.",
        "migrate",
        _build_migrate,
    ),
    WorkflowSpec(
        "full-cycle",
        "End-to-end research -> sandbox implementation -> independent review pipeline for a component.",
        "feature",
        _build_full_cycle,
    ),
]}


def get(name: str) -> WorkflowSpec:
    try:
        return WORKFLOWS[name]
    except KeyError:
        raise ValueError(f"unknown workflow {name!r}; choose one of {', '.join(WORKFLOWS)}") from None


def handoff_needs_wrap(prev_agent: str, next_agent: str) -> bool:
    """True when passing prev_agent's output to next_agent crosses the web -> exec boundary."""
    prev_web, _ = registry._reach(prev_agent, registry.AGENTS)
    _, next_exec = registry._reach(next_agent, registry.AGENTS)
    return prev_web and next_exec


def plan_workflow(
    name: str,
    task: str,
    settings: Settings,
    module: str | None = None,
    area: str | None = None,
    focus: str | None = None,
    backend: str | None = None,
    model: str | None = None,
) -> list[dict]:
    """Resolve a workflow into its ordered execution plan (used by --dry-run and run_workflow)."""
    wf = get(name)
    steps = wf.builder(task, module, area, focus)
    resolved: list[dict] = []
    prev_agent: str | None = None
    for idx, step in enumerate(steps, 1):
        spec = registry.get(step.agent)
        step_backend = settings.backend_for(spec.name, backend)
        try:
            step_model = settings.model_for(spec.name, model, step_backend) or "(CLI default)"
        except Exception:
            step_model = "(not set: --model)"
        wrapped = bool(prev_agent and handoff_needs_wrap(prev_agent, spec.name))
        resolved.append({
            "step": idx,
            "stage": step.stage,
            "agent": spec.name,
            "module": step.module,
            "backend": step_backend,
            "model": step_model,
            "purpose": step.purpose,
            "writes_code": spec.writes_code,
            "untrusted_handoff_wrap": wrapped,
            "prompt": step.prompt_template.format(task=task),
        })
        prev_agent = spec.name
    return resolved


def run_workflow(
    name: str,
    task: str,
    settings: Settings,
    module: str | None = None,
    area: str | None = None,
    focus: str | None = None,
    backend: str | None = None,
    model: str | None = None,
) -> list[dict]:
    """Execute each stage of a workflow sequentially, wrapping web->exec handoffs."""
    from qumo_agents import backends
    from qumo_agents.config import REPO_ROOT
    from qumo_agents.graph import run_agent

    plan = plan_workflow(name, task, settings, module, area, focus, backend, model)
    results: list[dict] = []
    prev_output = ""
    prev_agent: str | None = None

    for item in plan:
        spec = registry.get(item["agent"])
        step_prompt = item["prompt"]
        if item["module"]:
            m = modules.get(item["module"])
            step_prompt = f"Module: {m.name} ({m.summary}) Code: {', '.join(m.paths)}.\n\n{step_prompt}"
        if prev_output:
            handoff = prev_output
            if prev_agent and handoff_needs_wrap(prev_agent, spec.name):
                handoff = untrusted.wrap(
                    handoff,
                    f"workflow stage {item['step'] - 1} ({prev_agent})",
                    untrusted.MAX_REPORT_CHARS,
                )
            step_prompt = f"{step_prompt}\n\nPrevious stage output ({prev_agent}):\n{handoff}"

        step_backend = item["backend"]
        if step_backend == "mojo":
            out = backends.run_mojo_backend(spec, step_prompt, settings, model, item["module"])
        elif step_backend in API_BACKENDS:
            out = asyncio.run(run_agent(spec, step_prompt, settings, model, backend=step_backend))
        else:
            out = backends.run_cli_backend(step_backend, spec, step_prompt, settings, model)

        results.append({
            "step": item["step"],
            "stage": item["stage"],
            "agent": spec.name,
            "backend": step_backend,
            "untrusted_handoff_wrap": item["untrusted_handoff_wrap"],
            "output": out,
        })
        prev_output = out
        prev_agent = spec.name

    return results


def validate_workflows() -> None:
    """Enforced at import: every workflow and research area references valid agents and modules."""
    for area, (agent, mod) in RESEARCH_AREAS.items():
        registry.get(agent)
        modules.get(mod)
    for wf in WORKFLOWS.values():
        steps = wf.builder("sample task", None, None, None)
        if not steps:
            raise RuntimeError(f"workflow {wf.name!r} has no steps")
        for s in steps:
            registry.get(s.agent)
            if s.module is not None:
                modules.get(s.module)


validate_workflows()
