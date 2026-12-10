"""The AI side: a tool-calling loop between a language model and QUMO's MCP tools.

Two kinds of model drive the same loop:

* any OpenAI-compatible `/chat/completions` endpoint (OpenRouter, Ollama, LM Studio, vLLM);
* `ScriptedModel`, whose decisions are written down in `scenarios.py`. It is for rehearsals and for
  a stage without network. Its MCP calls are real; its choices are not a model's, and every event
  says so (`scripted: true`).

The model only sees the tools in `ALLOWED_TOOLS`, and only those the server marks read-only. No
tool submits a job: that step belongs to the person at the browser (see `hardware.py`).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Callable

ALLOWED_TOOLS = ("qumo_validate_qasm", "qumo_run_qasm", "qumo_draw", "qumo_statevector",
                 "qumo_circuit_info", "qumo_transpile", "qumo_describe", "qumo_qec_memory",
                 "qumo_estimate_resources", "qumo_expectation", "qumo_vqe")
# Ceilings for a tool whose cost grows with its arguments: the MCP server has one thread, so one
# oversized call would stall the page for everyone watching.
LIMITS = {"qumo_qec_memory": {"distance": 11, "rounds": 25, "shots": 200_000},
          "qumo_vqe": {"num_qubits": 12, "layers": 6, "maxiter": 500}}
# A circuit counts as the model's answer once one of these has accepted it.
PROVING_TOOLS = ("qumo_run_qasm", "qumo_validate_qasm")
MAX_STEPS = 12
MAX_TOOL_TEXT = 6000
MAX_STREAM_CHARS = 200_000
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-opus-5.5"
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,99}\Z")
HTTP_HINTS = {401: "the API key was rejected", 402: "the account has no credit",
              404: "no such model, or it does not support tool calling", 429: "rate limited: wait and try again"}

SYSTEM_PROMPT = """You help a person explore quantum computing with the QUMO tools. Decide what the request is.

A. A circuit or an algorithm:
1. Write OpenQASM 3.0 with at most 10 qubits, ending in measurements into a bit register. Do not use `if` on
   measurement results: write corrections as controlled gates (deferred measurement) so hardware export works.
2. Check the circuit with qumo_validate_qasm. If it fails, read the QM-E code and hint, fix, check again.
3. Always send the code through these tools, never only in your answer. Run it with qumo_run_qasm and compare
   the counts with what the theory predicts.

B. Error correction (logical error rates, surface or repetition codes, thresholds): do not write a circuit.
Call qumo_qec_memory once per point, for example distances 3, 5 and 7 at one or two physical error rates p,
with 20000 shots each. The page draws the chart.

C. What a circuit would cost on error-corrected hardware: call qumo_estimate_resources on it.

D. An optimisation (choosing items, a portfolio, a schedule): write the cost as a Pauli sum of Z and ZZ terms,
one qubit per item, and build a QAOA circuit for it (A applies). qumo_expectation gives the circuit's average
cost and qumo_vqe the lowest; check small cases by trying every choice. You have no market or live data:
say so, use clearly labelled illustrative numbers, and never present the result as financial advice.

Finish with a short explanation in the person's language, in Markdown: what was done and what the numbers
show. Use only numbers the tools returned.
You cannot send jobs to hardware; the person decides that in the web page."""

PROVIDERS = {
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "key_env": None},
}


class AgentError(RuntimeError):
    pass


def read_stream(lines, on_delta: Callable[[str, str, str], None] | None = None) -> dict:
    """Assemble one assistant message from the server-sent events of a streamed completion.

    `on_delta(kind, name, text)` gets every fragment as it arrives: kind "text" for prose, "call"
    for a function call being written (name set, text = the next piece of its JSON arguments).
    """
    content, calls, size, chunks = [], {}, 0, 0
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue  # blank separators and ": keep-alive" comments
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            raise AgentError("the model stream reported an error")
        chunks += 1
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            if text:
                content.append(text)
                size += len(text)
                if on_delta:
                    on_delta("text", "", text)
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part.get("index", 0),
                                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = part.get("id") or call["id"]
                function = part.get("function") or {}
                if function.get("name") and not call["function"]["name"]:
                    call["function"]["name"] = function["name"]
                fragment = function.get("arguments") or ""
                call["function"]["arguments"] += fragment
                size += len(fragment)
                if on_delta:
                    on_delta("call", call["function"]["name"], fragment)
        if size > MAX_STREAM_CHARS:
            raise AgentError("the model's reply is too long")
    if not chunks:
        raise ValueError("empty stream")
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    return message


def live_modes(openrouter_model: str = "", ollama_model: str = "", ollama_url: str | None = None) -> dict:
    """What a typed prompt can be sent to. Reads whether a key exists, never shows it, and asks only
    the local server which models it has."""
    key = bool(os.environ.get(PROVIDERS["openrouter"]["key_env"]))
    base = (ollama_url or PROVIDERS["ollama"]["base_url"]).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/models", timeout=2) as response:
            local = [str(m["id"]) for m in json.load(response).get("data") or []]
        local_reason = "" if local else "the local server has no models: `ollama pull <a model with tool calling>`"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        local, local_reason = [], f"no local model server at {base}"
    if ollama_model:
        local = [ollama_model] + [m for m in local if m != ollama_model]
        local_reason = ""
    return {
        "openrouter": {"ready": key, "model": openrouter_model or DEFAULT_OPENROUTER_MODEL, "models": [],
                       "reason": "" if key else "export OPENROUTER_API_KEY and restart the server"},
        "ollama": {"ready": bool(local), "model": local[0] if local else "", "models": local,
                   "reason": local_reason},
    }


def over_limit(name: str, arguments: dict) -> str:
    """Why this call is too large for the demo, or "" when it is fine."""
    for key, top in LIMITS.get(name, {}).items():
        value = arguments.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > top:
            return f"this demo limits '{key}' of {name} to {top}"
    return ""


def llm_tools(mcp_tools: list[dict]) -> list[dict]:
    """The MCP tool list in the function-calling shape, filtered by the allow-list and readOnlyHint."""
    out = []
    for tool in mcp_tools:
        if tool["name"] in ALLOWED_TOOLS and tool.get("annotations", {}).get("readOnlyHint") is True:
            out.append({"type": "function", "function": {"name": tool["name"], "description": tool["description"],
                                                         "parameters": tool["inputSchema"]}})
    return out


class ChatModel:
    scripted = False

    def __init__(self, provider: str, model: str, base_url: str | None = None, timeout: float = 120.0):
        if provider not in PROVIDERS:
            raise AgentError(f"unknown provider '{provider}'")
        preset = PROVIDERS[provider]
        self.provider, self.model, self.timeout = provider, model, timeout
        self.base_url = (base_url or preset["base_url"]).rstrip("/")
        self._key = os.environ.get(preset["key_env"]) if preset["key_env"] else None
        if preset["key_env"] and not self._key:
            raise AgentError(f"set {preset['key_env']} in the environment of the server")
        if not _MODEL_ID.match(model or ""):
            raise AgentError(f"write a model id for {provider} (letters, digits, _ . : / -)")

    def complete(self, messages: list[dict], tools: list[dict], on_delta: Callable | None = None) -> dict:
        request_body = {"model": self.model, "messages": messages, "temperature": 0, "stream": True}
        if tools:
            request_body["tools"] = tools
        body = json.dumps(request_body).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "qumo-web-demo"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                if "text/event-stream" in response.headers.get("Content-Type", ""):
                    return read_stream(response, on_delta)
                data = json.load(response)  # a server that ignores "stream"
            return data["choices"][0]["message"]
        except urllib.error.HTTPError as exc:
            hint = HTTP_HINTS.get(exc.code)
            raise AgentError(f"{self.provider} answered HTTP {exc.code}" + (f": {hint}" if hint else "")) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise AgentError(f"cannot reach {self.provider} at {self.base_url}") from None
        except (KeyError, IndexError, ValueError):
            raise AgentError(f"{self.provider} sent a reply without a message") from None


class ScriptedModel:
    scripted = True
    provider = "scripted"
    model = "recorded decisions"

    def __init__(self, steps: list[dict]):
        self._steps = iter(steps)

    def complete(self, messages: list[dict], tools: list[dict], on_delta: Callable | None = None) -> dict:
        step = next(self._steps, None)
        if step is None:
            raise AgentError("the script has no more steps")
        if "answer" in step:
            return {"role": "assistant", "content": step["answer"]}
        call = {"id": f"script-{len(messages)}", "type": "function",
                "function": {"name": step["tool"], "arguments": json.dumps(step["arguments"])}}
        return {"role": "assistant", "content": step.get("say", ""), "tool_calls": [call]}


def run_agent(prompt: str, model, mcp, emit: Callable[[dict], None]) -> str:
    """Drive the loop, report each step through `emit`, and return the proven circuit ("" if none)."""
    tools = llm_tools(mcp.tools)
    offered = {t["function"]["name"] for t in tools}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    emit({"type": "start", "provider": model.provider, "model": model.model, "scripted": model.scripted,
          "tools": sorted(offered)})
    circuit = ""
    for turn in range(1, MAX_STEPS + 1):
        emit({"type": "waiting", "turn": turn, "scripted": model.scripted})
        reply = model.complete(messages, tools, lambda kind, name, text: emit(
            {"type": "delta", "kind": kind, "name": name, "text": text}))
        calls = reply.get("tool_calls") or []
        text = reply.get("content") or ""
        messages.append({"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})})
        if not calls:
            emit({"type": "answer", "text": text, "scripted": model.scripted, "has_circuit": bool(circuit)})
            return circuit
        if text:
            emit({"type": "thought", "text": text, "scripted": model.scripted})
        for call in calls:
            name = call.get("function", {}).get("name", "")
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError
            except (ValueError, KeyError):
                arguments = None
            if name not in offered:
                content = f"tool '{name}' is not available in this demo"
                emit({"type": "refused", "tool": name, "reason": content})
            elif arguments is None:
                content = "the arguments are not a JSON object"
                emit({"type": "refused", "tool": name, "reason": content})
            elif over_limit(name, arguments):
                content = over_limit(name, arguments)
                emit({"type": "refused", "tool": name, "reason": content})
            else:
                emit({"type": "calling", "tool": name, "arguments": arguments})
                result = mcp.call_tool(name, arguments, lambda d, m: emit({"type": "mcp", "direction": d,
                                                                         "message": m}))
                failed = bool(result.get("isError"))
                structured = result.get("structuredContent", {})
                emit({"type": "tool", "tool": name, "ok": not failed, "arguments": arguments, "result": structured})
                valid = name != "qumo_validate_qasm" or structured.get("valid") is True
                if name in PROVING_TOOLS and not failed and valid and isinstance(arguments.get("qasm"), str):
                    circuit = arguments["qasm"]
                    emit({"type": "circuit", "qasm": circuit})
                content = "\n".join(c.get("text", "") for c in result.get("content", []))
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": content[:MAX_TOOL_TEXT]})
    raise AgentError(f"the model did not finish in {MAX_STEPS} steps")

