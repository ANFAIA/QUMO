"""Model refusals and the file-tool names, offline.

deepagents 0.7.33+ raises ModelRefusalError when a model refuses (ModelRefusalMiddleware is
on by default). The run must end with one clear error, not a traceback. The repo file tools
(read_file, write_file, edit_file) share their names with deepagents' own file tools; the
model must see one schema per name, and it must be the repo version. No MCP server is
needed: load_shared_tools is replaced, and the model is scripted.
"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from qumo_agents import cli, graph, registry
from qumo_agents.config import Settings
from qumo_agents.tools import repo

REFUSAL = AIMessage(content=[{"type": "refusal", "refusal": "I can't help with that.",
                              "extras": {"category": "policy"}}])


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def no_mcp(monkeypatch):
    async def shared(need_alphaxiv):
        return {"qumo": [], "alphaxiv": []}

    monkeypatch.setattr(graph, "load_shared_tools", shared)


def test_a_refusal_ends_the_run_with_a_clear_error(no_mcp):
    with pytest.raises(graph.AgentRefusedError) as info:
        asyncio.run(graph.run_agent(registry.get("research-watch"), "task", Settings.load(),
                                    model_factory=lambda m: ScriptedModel(messages=iter([REFUSAL]))))
    message = str(info.value)
    assert message.startswith("research-watch: Model refused")
    assert "category='policy'" in message and "I can't help with that" in message
    assert message.endswith("choose another model with --model.")
    assert isinstance(info.value.__cause__, ModelRefusalError)


def test_the_cli_prints_a_refusal_as_one_error_line(no_mcp, monkeypatch, capsys):
    original = graph.run_agent

    async def scripted(spec, task, settings, model_override=None, **kwargs):
        return await original(spec, task, settings, model_override,
                              model_factory=lambda m: ScriptedModel(messages=iter([REFUSAL])))

    monkeypatch.setattr(graph, "run_agent", scripted)
    code = cli.main(["run", "research-watch", "task", "--backend", "openrouter"])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err.startswith("error: research-watch: Model refused")
    assert captured.err.count("\n") == 1 and "Traceback" not in captured.err


def test_the_model_is_offered_one_schema_per_file_tool_name_and_it_is_the_repo_version(no_mcp):
    offered = []

    class Recording(ScriptedModel):
        def bind_tools(self, tools, **kwargs):
            offered.append(list(tools))
            return self

    agent = graph.build_agent(registry.get("autoresearch"), Settings.load(), {"qumo": [], "alphaxiv": []},
                              lambda m: Recording(messages=iter([AIMessage("ok")])))
    asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": "hi"}]}))
    names = [t.name for t in offered[0]]
    assert len(names) == len(set(names))
    by_name = {t.name: t for t in offered[0]}
    for tool in (repo.read_file, repo.write_file, repo.edit_file):
        assert by_name[tool.name].description == tool.description
