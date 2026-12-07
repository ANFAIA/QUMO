#!/usr/bin/env python3
"""A web page where an AI writes a circuit through QUMO's MCP server and a person runs it on a service.

Reproduces: QUMO's own demo of an MCP tool-calling loop followed by a human-approved hardware run
Source: https://modelcontextprotocol.io/specification/2025-06-18
Source: https://quantum.cloud.ibm.com/docs/en/guides/execution-modes
Framework: QUMO - https://github.com/ANFAIA/QUMO

Page -> server.py -> (1) agent.py: a model calls read-only QUMO tools through mcp_client.py, which
speaks JSON-RPC to `build/qumo mcp`; every message is shown live. (2) `qumo_transpile` for a chosen
topology. (3) hardware.py: the `qumo_hardware` plugin plans, and only a person can submit.

Offline by default: the scripted mode records the model's decisions (the MCP calls are real) and the
offline targets are IBM's `fake_torino` snapshot with Aer noise and QUMO's vendor-neutral noisy
emulators. Your own prompt goes to a live model: OpenRouter (key in OPENROUTER_API_KEY; it costs
money) or a local OpenAI-compatible server, both detected at start.
A real service needs --allow-hardware, your own provider account and a typed confirmation.

Run:   make cli py && bench/.venv/bin/python examples/heterogeneous/web_mcp/web_mcp_demo.py
Check: the same command with --check (headless, no network, nothing leaves the machine).
example-meta: {"framework": "qumo", "tier": "fast", "timeout": 120, "requires": ["cli", "qumo_py"], "args": ["--check"]}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for extra in (HERE, REPO / "plugins" / "hardware", HERE.parents[1]):
    sys.path.insert(0, str(extra))

from agent import live_modes  # noqa: E402
from hardware import IsolatedHardware  # noqa: E402
from mcp_client import McpClient, McpError  # noqa: E402
from server import Demo, make_server  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8808)
    parser.add_argument("--qumo", type=Path, default=REPO / "build" / "qumo", help="the CLI built by `make cli`")
    parser.add_argument("--openrouter-model", default="", help="model id offered first for OpenRouter")
    parser.add_argument("--ollama-model", default="", help="local model offered first (default: the first installed)")
    parser.add_argument("--ollama-url", default=None, help="another OpenAI-compatible local server, with /v1")
    parser.add_argument("--allow-hardware", action="store_true",
                        help="let the page submit to remote services after a typed confirmation")
    parser.add_argument("--max-cost", type=float, default=30.0,
                        help="cap per remote job, in the provider's unit (IBM: QPU seconds)")
    parser.add_argument("--check", action="store_true", help="headless self-test, then exit")
    args = parser.parse_args()

    if args.check:
        from checks import run_checks

        return run_checks(args.qumo)

    try:
        mcp = McpClient(args.qumo)
    except McpError as exc:
        print(exc, file=sys.stderr)
        return 1
    live = live_modes(args.openrouter_model, args.ollama_model, args.ollama_url)
    demo = Demo(mcp, IsolatedHardware(args.allow_hardware, args.max_cost), live, {"ollama": args.ollama_url})
    try:
        server = make_server(demo, args.port)
    except OSError as exc:
        print(f"cannot listen on port {args.port} ({exc.strerror}): choose another with --port", file=sys.stderr)
        mcp.close()
        return 1
    print(f"QUMO + MCP demo: http://127.0.0.1:{server.server_address[1]}/   (Ctrl+C stops it)")
    for name, mode in live.items():
        print(f"own prompts with {name}: " + (f"ready, {mode['model']}" if mode["ready"] else mode["reason"]))
    if args.allow_hardware:
        print("Remote submission is ON: a confirmed run uses your provider account and may cost money.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        mcp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
