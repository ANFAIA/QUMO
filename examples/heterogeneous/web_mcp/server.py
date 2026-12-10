"""The web server: loopback only, standard library only.

A page that can start billable jobs must not be drivable by another web page, so every request is
checked: the `Host` header must name this loopback server (DNS rebinding), every API call carries a
per-run token that only the served page knows, an `Origin` other than our own is refused, and
bodies are small JSON. Replies that take time are streamed as one JSON event per line.
"""

from __future__ import annotations

import hmac
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import AgentError, ChatModel, ScriptedModel, run_agent
from explain import ExplainError, analyse, clean_counts, ideal_counts, narrate_messages, report
from hardware import MAX_SHOTS, OFFLINE_TARGETS, DemoError, Hardware
from mcp_client import McpClient, McpError
from optimize import CHECK_SHOTS, METHODS, Failed, compile_best, same_distribution
from scenarios import SCENARIOS
import portfolio
from shor import SHOR, run_report
from stages import gate_counts, native_stage

PAGE = Path(__file__).with_name("index.html")
MAX_BODY = 20_000
CSP = ("default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Demo:
    """What the handlers share: the MCP process, the model settings and the hardware gate."""

    def __init__(self, mcp: McpClient, hardware: Hardware, live: dict[str, dict], base_urls: dict[str, str]):
        self.mcp, self.hardware = mcp, hardware
        self.live, self.base_urls = live, base_urls
        self.token = secrets.token_urlsafe(32)

    def config(self) -> dict:
        return {
            "server": self.mcp.server_info,
            "tools": [t["name"] for t in self.mcp.tools],
            "handshake": [{"direction": d, "message": m} for d, m in self.mcp.handshake],
            "scenarios": [{"id": k, "title": v["title"], "prompt": v["prompt"]} for k, v in SCENARIOS.items()],
            "live": self.live,
            "targets": OFFLINE_TARGETS,
            "allow_hardware": self.hardware.allow_remote,
            "max_cost": self.hardware.max_cost,
            "max_shots": MAX_SHOTS,
        }

    def model(self, mode: str, scenario: str, model_id: str = ""):
        if mode == "scripted":
            if scenario not in SCENARIOS:
                raise DemoError("unknown scenario")
            return ScriptedModel(SCENARIOS[scenario]["steps"]), SCENARIOS[scenario]["prompt"]
        known = self.live.get(mode, {})
        if not known.get("ready"):
            raise DemoError(known.get("reason") or "this kind of model is not available")
        return ChatModel(mode, model_id or known["model"], self.base_urls.get(mode)), None


class Handler(BaseHTTPRequestHandler):
    demo: Demo  # set by make_server

    def log_message(self, *args):  # quiet on stage
        pass

    def _host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict) -> None:
        self._send(status, json.dumps(value).encode(), "application/json")

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"error": "forbidden host"})
        if self.path != "/":
            return self._json(404, {"error": "not found"})
        nonce = secrets.token_urlsafe(16)
        page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", self.demo.token).replace("__NONCE__", nonce)
        self._send(200, page.encode(), "text/html; charset=utf-8",
                   {"Content-Security-Policy": CSP.format(nonce=nonce)})

    def _body(self) -> dict:
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            raise DemoError("expected application/json")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= MAX_BODY:
            raise DemoError("request too large")
        value = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(value, dict):
            raise DemoError("expected a JSON object")
        return value

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self._host_ok() or (origin and origin != f"http://{self.headers.get('Host')}"):
            return self._json(403, {"error": "forbidden origin"})
        if not hmac.compare_digest(self.headers.get("X-Demo-Token", "").encode(), self.demo.token.encode()):
            return self._json(403, {"error": "missing or wrong token: reload the page"})
        try:
            body = self._body()
            if self.path == "/api/config":
                return self._json(200, self.demo.config())
            if self.path == "/api/agent":
                return self._agent(body)
            if self.path == "/api/explain":
                facts, context = self._facts(body)
                text = report(facts, **context)
                if str(body.get("qasm", "")).strip() == SHOR.strip():  # only for the circuit it was derived from
                    text = run_report(clean_counts(body.get("counts"))) + "\n\n## Compared with the ideal circuit\n\n" + text
                elif str(body.get("qasm", "")).strip() == portfolio.PORTFOLIO.strip():
                    text = portfolio.run_report(clean_counts(body.get("counts"))) + "\n\n## Compared with the ideal circuit\n\n" + text
                return self._json(200, {"facts": facts, "markdown": text})
            if self.path == "/api/narrate":
                return self._narrate(body)
            if self.path == "/api/transpile":
                return self._transpile(body)
            if self.path == "/api/execute":
                return self._json(200, self.demo.hardware.execute(
                    str(body.get("qasm", "")), str(body.get("target", "")), int(body.get("shots", 1024)),
                    submit=body.get("submit") is True, confirm_text=str(body.get("confirm_text", "")),
                    provider=str(body.get("provider", "")), backend=str(body.get("backend", ""))))
            if self.path == "/api/result":
                return self._json(200, self.demo.hardware.result(str(body.get("job_id", ""))))
            return self._json(404, {"error": "not found"})
        except (DemoError, McpError, AgentError, ExplainError) as exc:
            return self._json(400, {"error": str(exc)})
        except (ValueError, TypeError):
            return self._json(400, {"error": "malformed request"})

    def _transpile(self, body: dict) -> None:
        messages: list[dict] = []
        qasm, target = str(body.get("qasm", "")), str(body.get("target", ""))

        method = str(body.get("method", "standard"))
        if method not in METHODS:
            raise DemoError("unknown compilation method")
        record = lambda d, m: messages.append({"direction": d, "message": m})  # noqa: E731

        def transpile(arguments: dict, show: bool = True) -> dict:
            return self.demo.mcp.call_tool("qumo_transpile", arguments, record if show else None)

        stages, summary, check = {}, None, None
        try:
            result, summary = compile_best(transpile, qasm, target, method)
            ok = True
        except Failed as exc:
            ok, result = False, exc.structured
        if ok:
            check = same_distribution(lambda source: self.demo.mcp.call_tool(
                "qumo_run_qasm", {"qasm": source, "shots": CHECK_SHOTS, "seed": 5}), qasm, result.get("qasm", ""))
            native = native_stage(transpile, qasm, target, result, summary["seed"])
            if native:
                stages["native"] = native
            stages["original"] = {"qasm": qasm, "gate_counts": gate_counts(qasm)}
            stages["final"] = {"qasm": result.get("qasm", ""), "gate_counts": gate_counts(result.get("qasm", ""))}
        self._json(200, {"ok": ok, "result": result, "stages": stages, "summary": summary, "check": check,
                         "mcp": messages})

    def _facts(self, body: dict) -> tuple[dict, dict]:
        counts = clean_counts(body.get("counts"))
        facts = analyse(ideal_counts(self.demo.mcp, str(body.get("qasm", ""))), counts)
        context = {"target": str(body.get("target_name", ""))[:80], "remote": body.get("remote") is True,
                   "mock": body.get("mock") is True}
        return facts, context

    def _narrate(self, body: dict) -> None:
        mode = str(body.get("mode", ""))
        if mode not in ("openrouter", "ollama"):
            raise DemoError("an AI explanation needs a live model")
        model, _ = self.demo.model(mode, "", str(body.get("model", "")).strip())
        facts, context = self._facts(body)
        messages = narrate_messages(str(body.get("prompt", ""))[:2000], str(body.get("qasm", "")), facts, **context)
        emit = self._start_stream()
        try:
            reply = model.complete(messages, [], lambda kind, name, text: emit(
                {"type": "delta", "kind": kind, "name": name, "text": text}))
            emit({"type": "answer", "text": reply.get("content") or "", "model": model.model})
        except AgentError as exc:
            emit({"type": "error", "text": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _start_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()  # HTTP/1.0: the stream ends when the connection closes

        def emit(event: dict) -> None:
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()

        return emit

    def _agent(self, body: dict) -> None:
        mode = str(body.get("mode", "scripted"))
        model, recorded_prompt = self.demo.model(mode, str(body.get("scenario", "")),
                                                 str(body.get("model", "")).strip())
        prompt = recorded_prompt or str(body.get("prompt", "")).strip()
        if not prompt or len(prompt) > 2000:
            raise DemoError("write a request of at most 2000 characters")
        emit = self._start_stream()
        try:
            run_agent(prompt, model, self.demo.mcp, emit)
        except (AgentError, McpError) as exc:
            emit({"type": "error", "text": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass


def make_server(demo: Demo, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"demo": demo})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)
