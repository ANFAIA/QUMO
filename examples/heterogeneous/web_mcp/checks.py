"""The headless self-test of the demo: real MCP server, real HTTP server, offline targets only."""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from _checks import CheckLog
from agent import LIMITS, ChatModel, ScriptedModel, live_modes, llm_tools, run_agent
from explain import ExplainError, analyse, clean_counts, ideal_counts, report
from hardware import OFFLINE_TARGETS, DemoError, Hardware, IsolatedHardware
from mcp_client import McpClient
from optimize import METHODS, for_simulation, same_distribution, score
import portfolio
from scenarios import ADDER, GHZ, SCENARIOS, TELEPORT, draper_adder
from server import Demo, make_server
from shor import RANDOM_SHARE, SHOR, multiply, read_outcome, success_share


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


class _StreamingLlm(_FakeLlm):
    """The same replies as server-sent events, each function call cut into small fragments."""

    requests: list[dict] = []

    def do_POST(self):
        self.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        reply = self.replies[len(self.requests) - 1]
        deltas = [{"content": reply["content"]}] if "content" in reply else []
        for call in reply.get("tool_calls", []):
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            deltas.append({"tool_calls": [{"index": 0, "id": call["id"], "function": {"name": name}}]})
            deltas += [{"tool_calls": [{"index": 0, "function": {"arguments": arguments[i:i + 7]}}]}
                       for i in range(0, len(arguments), 7)]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b": keep-alive\n\n")
        for delta in deltas:
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def _serve(server: ThreadingHTTPServer) -> str:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def run_checks(qumo: Path) -> int:
    log = CheckLog("web_mcp_demo")
    os.environ["QUMO_HARDWARE_HOME"] = tempfile.mkdtemp(prefix="qumo-web-demo-")
    mcp = McpClient(qumo)
    demo = Demo(mcp, Hardware(), {}, {})
    offered = [t["function"]["name"] for t in llm_tools(mcp.tools)]
    log.check("MCP handshake lists the tools", len(mcp.tools) >= 20 and len(offered) == 11,
              f"server={len(mcp.tools)} offered={len(offered)}")

    circuit, events = _scripted(demo, "ghz")
    first = [e for e in events if e["type"] == "tool"][0]["result"]
    log.check("the wrong gate comes back as a coded error", first.get("valid") is False
              and first["errors"][0]["code"].startswith("QM-E"), first["errors"][0]["code"])
    counts = _counts(events)
    log.check("GHZ gives only 000 and 111", set(counts) == {"000", "111"}, str(counts))
    log.check("the proven circuit is the corrected one", circuit == GHZ)
    _, events = _scripted(demo, "qec")
    memory = [e for e in events if e["type"] == "tool" and e["tool"] == "qumo_qec_memory"]
    rate = {(e["arguments"]["p"], e["arguments"]["distance"]): e["result"] for e in memory}
    low = [rate[0.003, d]["logical_error_rate"] for d in (3, 5, 7)]
    high = [rate[0.02, d]["logical_error_rate"] for d in (3, 5, 7)]
    spread = 3 * math.hypot(rate[0.003, 3]["std_error"], rate[0.003, 7]["std_error"])
    log.check("below threshold the logical error falls with distance, beyond its error bars",
              low[0] > low[1] > low[2] and low[0] - low[2] > spread, str(low))
    log.check("above threshold a bigger code is worse", high[0] < high[1] < high[2], str(high))
    log.check("the error-correction script needs no circuit", events[-1]["type"] == "answer"
              and not events[-1]["has_circuit"] and len(memory) == 6)
    events = []
    too_big = {"distance": LIMITS["qumo_qec_memory"]["distance"] + 2, "shots": 100}
    run_agent("x", ScriptedModel([{"tool": "qumo_qec_memory", "arguments": too_big}, {"answer": "stopped"}]), mcp,
              events.append)
    log.check("an oversized experiment is refused before it runs", any(e["type"] == "refused" for e in events)
              and not any(e["type"] == "tool" for e in events))
    circuit, events = _scripted(demo, "portfolio")
    ranked = portfolio.ranking()
    brute = min(itertools.product((0, 1), repeat=portfolio.N), key=portfolio.cost)
    log.check("the portfolio energy is lowest at the best pair of stocks, by trying every choice",
              "".join(map(str, reversed(brute))) == portfolio.BEST["bits"] == ranked[0]["bits"]
              and len(ranked) == 6, portfolio.BEST["name"])
    vqe = [e["result"] for e in events if e["type"] == "tool" and e["tool"] == "qumo_vqe"]
    log.check("VQE's last answer is the best portfolio's energy, and the first stopped above it",
              len(vqe) == 2 and abs(vqe[1]["energy"] + portfolio.BEST["score"]) < 1e-6
              and vqe[0]["energy"] > vqe[1]["energy"] + 0.5, str([round(v["energy"], 3) for v in vqe]))
    expect = [e["result"] for e in events if e["type"] == "tool" and e["tool"] == "qumo_expectation"][0]
    exact = sum(portfolio.cost(tuple(int(b) for b in reversed(bits))) * n for bits, n in
                _counts(events).items()) / 1024
    log.check("the circuit's average energy agrees with its samples", abs(expect["expectation"] - exact) < 0.6,
              f"{expect['expectation']:.2f} vs {exact:.2f}")
    counts = _counts(events)
    log.check("QAOA measures the best portfolio most often", max(counts, key=counts.get) == portfolio.BEST["bits"]
              and counts[portfolio.BEST["bits"]] > 0.45 * 1024 and circuit == portfolio.PORTFOLIO,
              f"{counts[portfolio.BEST['bits']]} of 1024")
    log.check("the portfolio report reads the run", "Microsoft + Anthropic" in portfolio.run_report(counts)
              and "the right answer" in portfolio.run_report(counts))
    _, events = _scripted(demo, "teleport")
    counts = _counts(events)
    p_one = sum(n for bits, n in counts.items() if bits.replace(" ", "")[0] == "1") / 1024
    expected = math.sin(0.6) ** 2
    sigma = math.sqrt(expected * (1 - expected) / 1024)
    log.within("teleported P(1) within 5 sigma", p_one, expected - 5 * sigma, expected + 5 * sigma)

    _, events = _scripted(demo, "adder")
    log.check("the large adder gives 11 + 14 = 25 every time", _counts(events) == {format(25, "05b"): 1024},
              str(_counts(events)))
    sums = []
    for a, b in ((0, 0), (1, 1), (13, 22), (31, 31)):
        reply = mcp.call_tool("qumo_run_qasm", {"qasm": draper_adder(5, a, b), "shots": 64})
        sums.append(reply["structuredContent"]["counts"] == {format((a + b) % 32, "05b"): 64})
    log.check("the adder is right for other numbers too", all(sums), f"{sum(sums)}/{len(sums)}")
    # Inequalities only: routing tie-breaks, and so the exact totals, differ between platforms.
    swaps = {}
    for chip in ("heavy_hex:3/rz,sx,x,cz", "trapped_ion:11"):
        d = mcp.call_tool("qumo_transpile", {"qasm": ADDER, "target": chip, "level": 2})["structuredContent"]
        native = next(p for p in d["report"]["passes"] if p["pass"] == "basis")
        swaps[chip] = d["swaps"]
        log.check(f"the adder on {chip.split(':')[0]} grows in translation and shrinks in optimization",
                  d["gates_before"] < d["gates_after"] < native["gates"][1] and d["depth_after"] < native["depth"][1],
                  f"gates {d['gates_before']} to {native['gates'][1]} to {d['gates_after']}, "
                  f"depth {d['depth_before']} to {native['depth'][1]} to {d['depth_after']}")
    log.check("the adder needs SWAPs on heavy-hex and none with all-to-all ions",
              swaps["heavy_hex:3/rz,sx,x,cz"] > 0 and swaps["trapped_ion:11"] == 0, str(swaps))
    for target in OFFLINE_TARGETS:
        counts = demo.hardware.execute(ADDER, target["id"], 1024, submit=True)["counts"]
        log.check(f"{target['id']} still reads 25 most often under noise", max(counts, key=counts.get) == "11001",
                  f"{counts.get('11001', 0)}/1024")

    wrong_products = []
    for a in (4, 7):
        for y in range(1, 15):
            for on in (False, True):
                lines = ["qubit[1] k;", "qubit[4] w;", "bit[4] c;"] + (["x k[0];"] if on else [])
                lines += [f"x w[{i}];" for i in range(4) if y >> i & 1] + multiply(a, "k[0]") + ["c = measure w;"]
                source = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n' + "\n".join(lines)
                got = mcp.call_tool("qumo_run_qasm", {"qasm": source, "shots": 8})["structuredContent"]["counts"]
                if got != {format(a * y % 15 if on else y, "04b"): 8}:
                    wrong_products.append((a, y, on, got))
    log.check("Shor's multipliers by 4 and 7 mod 15 are right on every input", not wrong_products,
              f"56 cases, wrong={wrong_products[:2]}")
    _, events = _scripted(demo, "shor")
    counts = _counts(events)
    estimate = next(e["result"] for e in events if e["type"] == "tool" and e["tool"] == "qumo_estimate_resources")
    log.check("the Shor script ends with an error-corrected cost estimate",
              estimate["fault_tolerant"]["logical_qubits"] >= 8
              and estimate["fault_tolerant"]["physical_qubits_total"] > 100 * estimate["logical"]["num_qubits"],
              f"{estimate['fault_tolerant']['physical_qubits_total']} physical qubits")
    log.check("Shor measures only 0, 4, 8 and 12", set(counts) == {"0000", "0100", "1000", "1100"}, str(counts))
    for value, share in sorted(counts.items()):
        log.within(f"Shor outcome {value} near a quarter", share / 1024, 0.18, 0.32)
    log.check("the classical step gives 3 and 5 from 4 and 12 and nothing from 0 and 8",
              [read_outcome(m)["factors"] for m in (0, 4, 8, 12)] == [None, [3, 5], None, [3, 5]])
    log.within("about half the ideal shots give the factors", success_share(counts), 0.43, 0.57)
    for target in OFFLINE_TARGETS:
        noisy = demo.hardware.execute(SHOR, target["id"], 1024, submit=True)["counts"]
        log.check(f"{target['id']} Shor run beats random numbers", success_share(noisy) > RANDOM_SHARE + 0.15,
                  f"success={success_share(noisy):.3f} random={RANDOM_SHARE:.3f}")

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
    streaming = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingLlm)
    events = []
    circuit = run_agent("make a GHZ state", ChatModel("ollama", "fake", _serve(streaming) + "/v1"), mcp, events.append)
    written = "".join(e["text"] for e in events if e["type"] == "delta" and e["name"] == "qumo_run_qasm")
    log.check("a streamed function call is assembled and run", circuit == GHZ
              and _StreamingLlm.requests[0]["stream"] is True and json.loads(written)["qasm"] == GHZ,
              f"{sum(e['type'] == 'delta' for e in events)} fragments")
    kinds = [e["type"] for e in events]
    log.check("each call is announced before its result", kinds.index("waiting") < kinds.index("delta")
              < kinds.index("calling") < kinds.index("tool"))
    streaming.shutdown()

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
    _FakeLlm.requests.clear()
    saved, _FakeLlm.replies = _FakeLlm.replies, [{"content": "## Meaning\nboth agree"}]
    status, narrated = _status(f"http://127.0.0.1:{typed_server.server_address[1]}/api/narrate",
                               {"mode": "ollama", "model": "fake", "prompt": prompt, "qasm": GHZ,
                                "counts": {"000": 500, "111": 524}, "target_name": "t"}, headers)
    _FakeLlm.replies = saved
    sent = _FakeLlm.requests[0]
    log.check("the AI explanation gets the computed numbers and no tools",
              status == 200 and "tools" not in sent
              and json.loads(sent["messages"][1]["content"])["comparison"]["shots"] == 1024
              and json.loads(narrated.splitlines()[-1])["text"].startswith("## Meaning"))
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

    ideal = ideal_counts(mcp, GHZ)
    clean = analyse(ideal, {"000": 510, "111": 514})
    noisy = analyse(ideal, {"000": 440, "111": 430, "010": 154})
    log.check("a clean run is within sampling noise", not clean["beyond_sampling"] and clean["outside_ideal"] == 0,
              f"distance={clean['distance']:.4f} sampling={clean['sampling_distance']:.4f}")
    log.close("impossible outcomes are counted", noisy["outside_ideal"], 154 / 1024, 1e-12)
    log.check("a noisy run is flagged as more than sampling", noisy["beyond_sampling"]
              and "more than shot-to-shot" in report(noisy, "t", False, False))
    log.check("mock counts are labelled", "mock data" in report(clean, "t", True, True))
    refused = 0
    for bad in ({}, {"abc": 1}, {"000": -1}, {"000": 1.5}, {"000": 0}):
        try:
            clean_counts(bad)
        except ExplainError:
            refused += 1
    log.check("malformed counts are refused", refused == 5, f"{refused}/5")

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
    chosen = {}
    for method in METHODS:
        status, body = _status(base + "/api/transpile",
                               {"qasm": ADDER, "target": "heavy_hex:3/rz,sx,x,cz", "method": method}, good)
        data = json.loads(body)
        chosen[method] = data["summary"]["candidates"][data["summary"]["chosen"]]
        log.check(f"method {method} gives the same output as the original", data["ok"] and data["check"]["checked"]
                  and data["check"]["same"], f"2q={chosen[method]['twoq']} depth={chosen[method]['depth']}")
        log.check(f"method {method} keeps the hardware-native stage", "native" in data["stages"])
        if method == "search":
            rows = data["summary"]["candidates"]
            log.check("the search keeps the best of its candidates", len(rows) == 19
                      and score(chosen[method]) == min(score(r) for r in rows), f"{len(rows)} candidates")
    log.check("the search is never worse than any single method in 2-qubit gates",
              all(chosen["search"]["twoq"] <= chosen[m]["twoq"] for m in METHODS),
              str({m: v["twoq"] for m, v in chosen.items()}))
    two_qubit = {}
    for method in ("standard", "ai"):
        status, body = _status(base + "/api/transpile",
                               {"qasm": TELEPORT, "target": "heavy_hex:3/rz,sx,x,cz", "method": method}, good)
        data = json.loads(body)
        two_qubit[method] = data["result"]["two_qubit_after"]
    log.check("AI hybrid is no worse than standard on the teleport circuit", two_qubit["ai"] <= two_qubit["standard"]
              and data["check"]["same"], str(two_qubit))
    routed = mcp.call_tool("qumo_transpile", {"qasm": TELEPORT, "target": "heavy_hex:3/rz,sx,x,cz", "ai": True,
                                              "ai_level": 2})["structuredContent"]
    note = next(p["note"] for p in routed["report"]["passes"] if p["pass"].startswith("route"))
    log.check("the learned router is really loaded", "route_mlp" in note, note[:110])
    # The rewrite used by the output check: a reused measured qubit gets a copy, unused qubits go.
    sample = ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[9] q;\nbit[2] c;\nx q[7];\nc[0] = measure q[7];\n'
              'cx q[7], q[2];\ncx q[2], q[7];\ncx q[7], q[2];\nc[1] = measure q[2];\n')
    rewritten, reused = for_simulation(sample)
    outcomes = [mcp.call_tool("qumo_run_qasm", {"qasm": s, "shots": 100})["structuredContent"]["counts"]
                for s in (sample, rewritten)]
    log.check("deferring a reused measurement keeps the outcomes", reused == 1 and "qubit[3] q;" in rewritten
              and outcomes[0] == outcomes[1], f"{outcomes}")
    log.check("a whole-register statement is left alone", for_simulation(GHZ) == (GHZ, 0))
    wrong = same_distribution(lambda source: mcp.call_tool("qumo_run_qasm", {"qasm": source, "shots": 20000}),
                              GHZ, GHZ.replace("cx q[1], q[2];", ""))
    log.check("the output check catches a broken circuit", wrong["checked"] and not wrong["same"],
              f"distance={wrong['distance']:.3f}")
    status, body = _status(base + "/api/transpile", {"qasm": GHZ, "target": "grid:4x4/sc_cz", "method": "magic"}, good)
    log.check("an unknown compilation method is refused", status == 400)
    status, body = _status(base + "/api/explain", {"qasm": GHZ, "counts": {"000": 500, "111": 524},
                                                   "target_name": "ibm / fake_torino"}, good)
    log.check("the explanation is served without any model",
              status == 200 and "Difference from the ideal" in json.loads(body)["markdown"])
    status, body = _status(base + "/api/explain", {"qasm": SHOR, "counts": {"0100": 600, "0000": 400},
                                                   "target_name": "t"}, good)
    text = json.loads(body)["markdown"]
    log.check("the explanation of a Shor run works out the factors", "60.0% of the shots" in text
              and "15 = 3 × 5" in text, text[:60])
    status, body = _status(base + "/api/explain", {"qasm": portfolio.PORTFOLIO, "target_name": "t",
                                                   "counts": {"1001": 500, "1010": 300, "0111": 200}}, good)
    text = json.loads(body)["markdown"]
    log.check("the explanation of a portfolio run names the portfolio", "50.0% of the shots" in text
              and "Microsoft + Anthropic" in text and "not investment advice" in text, text[:60])
    status, body = _status(base + "/api/transpile", {"qasm": SHOR, "target": "heavy_hex:3/rz,sx,x,cz",
                                                     "method": "search"}, good)
    data = json.loads(body)
    log.check("the compiled Shor circuit keeps its output", data["ok"] and data["check"]["checked"]
              and data["check"]["same"], f"gates {data['result']['gates_before']} to {data['result']['gates_after']}")
    status, body = _status(base + "/api/narrate", {"qasm": GHZ, "counts": {"000": 1}, "mode": "scripted"}, good)
    log.check("an AI explanation needs a live model", status == 400, body.decode())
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
    stages = json.loads(body)["stages"]
    row = result["report"]["passes"][stages["native"]["pass_index"]]
    native_gates = {g: n for g, n in stages["native"]["gate_counts"].items() if g != "measure"}
    log.check("the hardware-native stage uses only the chip's gates and matches the chart",
              row["pass"] == "basis" and set(native_gates) <= {"rz", "sx", "x", "cz"}
              and sum(native_gates.values()) == row["gates"][1] and native_gates.get("cz") == row["2q"][1],
              f"{native_gates}")
    # CX layers of the final circuit, recounted here from the compiled QASM text.
    level: dict[str, int] = {}
    for line in result["qasm"].splitlines():
        qubits = re.findall(r"q\[(\d+)\]", line)
        if len(qubits) >= 2 and not line.startswith(("qubit", "bit")) and "measure" not in line:
            top = 1 + max(level.get(q, 0) for q in qubits)
            level.update({q: top for q in qubits})
    recounted = max(level.values(), default=0)
    log.check("CX layers match a recount of the compiled circuit", passes[-1]["2q_depth"][1] == recounted
              and all(a["2q_depth"][1] == b["2q_depth"][0] for a, b in zip(passes, passes[1:])),
              f"reported {passes[-1]['2q_depth'][1]}, recounted {recounted}")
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
