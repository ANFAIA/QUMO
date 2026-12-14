"""deepagents graphs for the QUMO agents (the openrouter back end).

Each agent is a deep agent with its prompt, its local tools, its subset of QUMO MCP tools
and, for research agents, alphaXiv's read tools. Agents that delegate get their
subagents as compiled deep agents (CompiledSubAgent), so delegation nests: the
orchestrator can call autoresearch, which can call research-watch.

deepagents' own file tools use its default state backend: a virtual file system that
lives in the run's state, never on disk. Real reads and writes go through the guarded
tools in tools/repo.py.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.exceptions import ModelRefusalError

from qumo_agents import registry, untrusted
from qumo_agents.config import Settings, chat_model
from qumo_agents.registry import AgentSpec
from qumo_agents.tools import alphaxiv, qumo_mcp


class AgentRefusedError(RuntimeError):
    """A model refused the request, so the run stopped there.

    deepagents 0.7.33+ raises ModelRefusalError on a refusal (ModelRefusalMiddleware is on
    by default). run_agent re-raises it as this RuntimeError, which the CLI prints as one
    `error:` line. A refusal inside a subagent does not reach here: deepagents reports it to
    the orchestrator as the subagent's result.
    """


async def load_shared_tools(need_alphaxiv: bool) -> dict[str, list]:
    """MCP tools loaded once per run and shared by every agent in the tree."""
    shared = {"qumo": await qumo_mcp.load_qumo_tools_async(), "alphaxiv": []}
    if need_alphaxiv and alphaxiv.available():
        shared["alphaxiv"] = await alphaxiv.load_alphaxiv_tools_async()
    return shared


def tools_for(spec: AgentSpec, shared: dict[str, list]) -> list:
    tools = registry.local_tools(spec)
    if spec.mcp_tools is None:
        tools += shared["qumo"]
    elif spec.mcp_tools:
        tools += [t for t in shared["qumo"] if t.name in spec.mcp_tools]
    if "research" in spec.tool_groups:
        tools += shared["alphaxiv"]
    return tools


def tree(spec: AgentSpec) -> list[AgentSpec]:
    """spec and every agent it can reach through delegation, each once."""
    seen, order, stack = set(), [], [spec.name]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        order.append(registry.get(name))
        stack.extend(registry.get(name).subagents)
    return order


def untrusted_answer(runnable, source: str):
    """runnable, with its final answer replaced by untrusted.wrap(answer): the form in which an
    agent that reaches code execution receives web-derived text from a subagent. The task tool
    returns the last non-empty AI message, so a wrapped copy appended as the last message is
    what the delegating agent reads."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    def wrap_result(result: dict) -> dict:
        text = ""
        for m in reversed(result.get("messages", [])):
            if isinstance(m, AIMessage) and m.text:
                text = m.text
                break
        return {**result, "messages": [*result.get("messages", []),
                                       AIMessage(untrusted.wrap(text, source))]}

    def run(state, config=None):
        return wrap_result(runnable.invoke(state, config))

    async def arun(state, config=None):
        return wrap_result(await runnable.ainvoke(state, config))

    return RunnableLambda(run, afunc=arun, name=source)


def build_agent(spec: AgentSpec, settings: Settings, shared: dict[str, list],
                model_factory: Callable[[str], Any], model_override: str | None = None,
                _cache: dict[str, Any] | None = None, _path: tuple[str, ...] = (), backend: str = "openrouter",
                _fallback: str | None = None):
    """Compile spec as a deep agent. model_factory maps a model id to a chat model,
    so tests can pass a fake model."""
    from deepagents import CompiledSubAgent, create_deep_agent

    cache = {} if _cache is None else _cache
    if spec.name in cache:
        return cache[spec.name]
    chosen = settings.model_for(spec.name, model_override, backend, _fallback)
    subagents = []
    for sub_name in spec.subagents:
        if sub_name in _path or sub_name == spec.name:
            continue  # never delegate back up the chain
        sub = registry.get(sub_name)
        runnable = build_agent(sub, settings, shared, model_factory, None, cache, _path + (spec.name,), backend,
                               _fallback=chosen if backend == "local" else None)
        if sub_name in spec.untrusted_subagents:
            runnable = untrusted_answer(runnable, sub_name)
        subagents.append(CompiledSubAgent(name=sub.name, description=sub.description, runnable=runnable))
    agent = create_deep_agent(
        model=model_factory(chosen),
        tools=tools_for(spec, shared),
        system_prompt=spec.prompt,
        subagents=subagents or None,
        name=spec.name,
    )
    cache[spec.name] = agent
    return agent


async def run_agent(spec: AgentSpec, task: str, settings: Settings, model_override: str | None = None,
                    model_factory: Callable[[str], Any] | None = None, recursion_limit: int = 200,
                    backend: str = "openrouter") -> str:
    factory = model_factory or (lambda model: chat_model(settings, backend, model))
    need_ax = any("research" in s.tool_groups for s in tree(spec))
    shared = await load_shared_tools(need_ax)
    agent = build_agent(spec, settings, shared, factory, model_override, backend=backend)
    try:
        result = await agent.ainvoke({"messages": [{"role": "user", "content": task}]},
                                     config={"recursion_limit": recursion_limit})
    except ModelRefusalError as exc:
        raise AgentRefusedError(
            f"{spec.name}: {str(exc).rstrip('.')}. The run stopped at the refusal; rephrase the task "
            "or choose another model with --model.") from exc
    last = result["messages"][-1]
    return last.content if isinstance(last.content, str) else str(last.content)
