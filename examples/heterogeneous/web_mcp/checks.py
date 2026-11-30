"""The headless self-test of the demo: real MCP server, real HTTP server, offline targets only."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from _checks import CheckLog
from agent import ChatModel, live_modes, llm_tools, run_agent
from hardware import OFFLINE_TARGETS, DemoError, Hardware, IsolatedHardware
from mcp_client import McpClient
from scenarios import GHZ, SCENARIOS, TELEPORT
from server import Demo, make_server


def _scripted(demo: Demo, name: str) -> tuple[str, list[dict]]:
    events: list[dict] = []
    model, prompt = demo.model("scripted", name)
    return run_agent(prompt, model, demo.mcp, events.append), events


def _counts(events: list[dict]) -> dict:
    return [e for e in events if e["type"] == "tool" and "counts" in e["result"]][-1]["result"]["counts"]


def _status(url: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, bytes]:
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers or {}), timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class _FakeLlm(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint that first asks for a tool the demo must refuse, then runs a circuit."""

    replies = [
        {"tool_calls": [{"id": "a", "type": "function", "function": {"name": "submit_job", "arguments": "{}"}}]},
        {"tool_calls": [{"id": "b", "type": "function", "function": {
            "name": "qumo_run_qasm", "arguments": json.dumps({"qasm": GHZ, "shots": 10})}}]},
        {"content": "done"},
    ]
    requests: list[dict] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        message = {"role": "assistant", **self.replies[len(self.requests) - 1]}
        body = json.dumps({"choices": [{"message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(server: ThreadingHTTPServer) -> str:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def run_checks(qumo: Path) -> int:
    log = CheckLog("web_mcp_demo")
    os.environ["QUMO_HARDWARE_HOME"] = tempfile.mkdtemp(prefix="qumo-web-demo-")
    mcp = McpClient(qumo)
    demo = Demo(mcp, Hardware(), {}, {})
    offered = [t["function"]["name"] for t in llm_tools(mcp.tools)]
    log.check("MCP handshake lists the tools", len(mcp.tools) >= 20 and len(offered) == 7,
              f"server={len(mcp.tools)} offered={len(offered)}")

    circuit, events = _scripted(demo, "ghz")
    first = [e for e in events if e["type"] == "tool"][0]["result"]
    log.check("the wrong gate comes back as a coded error", first.get("valid") is False
              and first["errors"][0]["code"].startswith("QM-E"), first["errors"][0]["code"])
    counts = _counts(events)
    log.check("GHZ gives only 000 and 111", set(counts) == {"000", "111"}, str(counts))
    log.check("the proven circuit is the corrected one", circuit == GHZ)
    _, events = _scripted(demo, "grover")
    log.check("Grover finds 11 every time", _counts(events) == {"11": 1024}, str(_counts(events)))
    _, events = _scripted(demo, "teleport")
    counts = _counts(events)
    p_one = sum(n for bits, n in counts.items() if bits.replace(" ", "")[0] == "1") / 1024
    expected = math.sin(0.6) ** 2
    sigma = math.sqrt(expected * (1 - expected) / 1024)
    log.within("teleported P(1) within 5 sigma", p_one, expected - 5 * sigma, expected + 5 * sigma)

    for target in OFFLINE_TARGETS:
        planned = demo.hardware.execute(GHZ, target["id"], 1000)
        ran = demo.hardware.execute(GHZ, target["id"], 1000, submit=True)
        good = (ran["counts"].get("000", 0) + ran["counts"].get("111", 0)) / 1000
        log.check(f"{target['id']} plans without submitting", planned["submitted"] is False
                  and planned["requires_confirmation"] is False)
        log.within(f"{target['id']} noisy GHZ weight on 000 and 111", good, 0.8, 1.0)

    for target in OFFLINE_TARGETS:
        counts = demo.hardware.execute(TELEPORT, target["id"], 1024, submit=True)["counts"]
        p_one = sum(n for bits, n in counts.items() if bits[0] == "1") / sum(counts.values())
        log.within(f"{target['id']} teleport under noise", p_one, 0.22, 0.43)
    for label, hardware, text in (("without --allow-hardware", Hardware(False), "some_backend"),
                                  ("without the typed backend name", Hardware(True), "yes")):
        try:
            hardware.execute(GHZ, "remote", 100, submit=True, confirm_text=text, provider="ibm",
                             backend="some_backend")
            log.check(f"remote submit refused {label}", False, "it was not refused")
        except DemoError as exc:
            log.check(f"remote submit refused {label}", True, str(exc))

    fake = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlm)
    model = ChatModel("ollama", "fake", _serve(fake) + "/v1")
    events = []
    circuit = run_agent("make a GHZ state", model, mcp, events.append)
    log.check("a live-model loop runs a circuit through MCP", circuit == GHZ and events[-1]["type"] == "answer")
    log.check("a tool outside the allow-list is refused",
              any(e["type"] == "refused" and e["tool"] == "submit_job" for e in events))
    fake.shutdown()

    demo.hardware = IsolatedHardware()  # what the web server uses
    # A typed prompt, over HTTP, to a stand-in local model: the text must reach the model unchanged.
    typed = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlm)
    url = _serve(typed) + "/v1"
    _FakeLlm.requests.clear()
    demo.live, demo.base_urls = live_modes(ollama_model="fake", ollama_url=url), {"ollama": url}
    typed_server = make_server(demo, 0)
    headers = {"Content-Type": "application/json", "X-Demo-Token": demo.token}
    prompt = "my own request: three entangled qubits"
    status, body = _status(_serve(typed_server) + "/api/agent",
                           {"mode": "ollama", "model": "fake", "prompt": prompt}, headers)
    events = [json.loads(line) for line in body.splitlines()]
    log.check("a typed prompt reaches the model and yields code",
              status == 200 and _FakeLlm.requests[0]["messages"][1]["content"] == prompt
              and any(e["type"] == "circuit" and e["qasm"] == GHZ for e in events))
    status, body = _status(f"http://127.0.0.1:{typed_server.server_address[1]}/api/agent",
                           {"mode": "ollama", "model": "bad model!", "prompt": prompt}, headers)
    log.check("a malformed model id is refused", status == 400, body.decode())
    typed_server.shutdown()
    typed_server.server_close()
    typed.shutdown()
    key = os.environ.pop("OPENROUTER_API_KEY", None)
    demo.live = live_modes(ollama_url="http://127.0.0.1:9/v1")
    if key is not None:
        os.environ["OPENROUTER_API_KEY"] = key
    log.check("without a key or a local server both live modes say why",
              all(not m["ready"] and m["reason"] for m in demo.live.values()))

    server = make_server(demo, 0)
    base = _serve(server)
    good = {"Content-Type": "application/json", "X-Demo-Token": demo.token}
    status, page = _status(base + "/")
    log.check("the page is served with its token", status == 200 and demo.token.encode() in page)
    log.check("a foreign Host is refused", _status(base + "/", headers={"Host": "attacker.example"})[0] == 403)
    log.check("a request without the token is refused",
              _status(base + "/api/config", {}, {"Content-Type": "application/json"})[0] == 403)
    log.check("a foreign Origin is refused",
              _status(base + "/api/config", {}, {**good, "Origin": "http://attacker.example"})[0] == 403)
    status, body = _status(base + "/api/agent", {"mode": "scripted", "scenario": "ghz"}, good)
    kinds = [json.loads(line)["type"] for line in body.splitlines()]
    log.check("the agent stream reaches the answer", status == 200 and "mcp" in kinds and kinds[-1] == "answer",
              f"{len(kinds)} events, {len(SCENARIOS)} scenarios")
    status, body = _status(base + "/api/transpile", {"qasm": GHZ, "target": "heavy_hex:3/rz,sx,x,cz"}, good)
    log.check("transpile through MCP over HTTP", status == 200 and json.loads(body)["ok"] is True)
    # The chart in step 2 reads the per-pass report: it must be an unbroken chain from input to output.
    result = json.loads(body)["result"]
    passes = result["report"]["passes"]
    chained = all(a[key][1] == b[key][0] for a, b in zip(passes, passes[1:]) for key in ("depth", "2q", "gates"))
    log.check("the per-pass report chains from the original to the final circuit", len(passes) > 3 and chained
              and passes[0]["depth"][0] == result["depth_before"] and passes[0]["2q"][0] == result["two_qubit_before"]
              and passes[-1]["2q"][1] == result["two_qubit_after"],
              f"{len(passes)} passes, last depth {passes[-1]['depth'][1]}, depth_after {result['depth_after']}")
    # Three requests, three server threads: the sequence that crashed before execution was isolated.
    for submit in (False, True, True):
        status, body = _status(base + "/api/execute", {"qasm": GHZ, "target": "ibm-fake-torino", "shots": 100,
                                                       "submit": submit}, good)
        reply = json.loads(body)
        log.check(f"execute over HTTP, submit={submit}", status == 200 and reply["submitted"] is submit,
                  str(reply.get("counts", reply.get("error", "planned"))))
    status, body = _status(base + "/api/execute", {"qasm": GHZ, "target": "remote", "shots": 100, "submit": True,
                                                   "provider": "ibm", "backend": "x", "confirm_text": "x"}, good)
    log.check("remote submit over HTTP is refused by default", status == 400 and b"--allow-hardware" in body)
    server.shutdown()
    server.server_close()
    mcp.close()
    log.finish()
    return 0
