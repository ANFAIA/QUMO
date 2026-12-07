"""A minimal MCP client for `qumo mcp` (JSON-RPC 2.0, one message per line, over stdio).

Written against the standard library only, so every byte that crosses the protocol can be shown
in the web page: `on_message(direction, message)` is called for each request and reply.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

PROTOCOL_VERSION = "2025-06-18"
# The server needs no credentials, so its environment carries none.
_ENV_KEEP = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "QUMO_MODEL_DIR")


class McpError(RuntimeError):
    pass


class McpClient:
    def __init__(self, binary: Path, timeout: float = 120.0):
        if not Path(binary).is_file():
            raise McpError(f"{binary} not found: run `make cli` at the repository root")
        self._timeout = timeout
        self._lock = threading.Lock()
        self._next_id = 0
        self._buffer = b""
        env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
        # The AI compiler passes look for their models under the current directory unless told where they
        # are; without this, starting the demo from another folder would silently fall back to heuristics.
        models = Path(binary).resolve().parent.parent / "models" / "ai_transpiler"
        if models.is_dir():
            env.setdefault("QUMO_MODEL_DIR", str(models))
        self._proc = subprocess.Popen([str(binary), "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.server_info: dict = {}
        self.instructions = ""
        self.tools: list[dict] = []
        self.handshake: list[tuple[str, dict]] = []
        record = lambda direction, message: self.handshake.append((direction, message))  # noqa: E731
        init = self._request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                            "clientInfo": {"name": "qumo-web-demo", "version": "1"}}, record)
        self.server_info = init.get("serverInfo", {})
        self.instructions = init.get("instructions", "")
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools = self._request("tools/list", {}, record).get("tools", [])

    def call_tool(self, name: str, arguments: dict, on_message: Callable | None = None) -> dict:
        """The `result` of tools/call. A tool failure is a result with isError, not an exception."""
        return self._request("tools/call", {"name": name, "arguments": arguments}, on_message)

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def _send(self, message: dict) -> None:
        self._proc.stdin.write((json.dumps(message) + "\n").encode())
        self._proc.stdin.flush()

    def _read_line(self, deadline: float) -> bytes:
        fd = self._proc.stdout.fileno()
        while b"\n" not in self._buffer:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                self._proc.kill()
                raise McpError("the MCP server did not answer in time and was stopped")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise McpError("the MCP server closed the connection")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line

    def _request(self, method: str, params: dict, on_message: Callable | None = None) -> dict:
        with self._lock:
            self._next_id += 1
            request = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params}
            if on_message:
                on_message("request", request)
            self._send(request)
            deadline = time.monotonic() + self._timeout
            while True:
                reply = json.loads(self._read_line(deadline))
                if reply.get("id") == self._next_id:
                    break
            if on_message:
                on_message("response", reply)
        if "error" in reply:
            raise McpError(f"{method}: {reply['error'].get('message')}")
        return reply["result"]
