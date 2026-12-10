"""`qumo/net` is the one HTTP/1.1 + TLS stack: the agent harness imports it, it keeps no copy.

The harness (agents/mojo) reports network failures with its own codes (QA-E104, QA-E105). It
used to get them from seven modules generated out of qumo/net by text substitution. It now
imports qumo/net as it is and translates the two codes where it catches a network error
(`net_text` / `from_net` in agents/mojo/qumo_agent/core/errors.mojo; the agent's
tests/test_core_messages.mojo checks them). This test keeps the copy from coming back and the
two packages from naming each other the wrong way round.
"""

from std.os.path import exists, isdir
from std.testing import assert_true

comptime SOURCE_DIR = "qumo/net"
comptime AGENT_DIR = "agents/mojo/qumo_agent"


def _read(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def net_modules() -> List[String]:
    return ["url", "ossl", "tls", "socket", "http", "guard", "sse", "fdutil", "libc", "errors"]


def test_the_agent_keeps_no_copy() raises:
    assert_true(not isdir(AGENT_DIR + "/net"), AGENT_DIR + "/net exists again: import qumo.net instead of copying it")
    for name in net_modules():
        assert_true(exists(SOURCE_DIR + "/" + name + ".mojo"), SOURCE_DIR + "/" + name + ".mojo is missing")


def test_sources_carry_no_agent_names() raises:
    """qumo/net stays below the agent: it neither imports it nor raises its codes."""
    for name in net_modules():
        var src = _read(SOURCE_DIR + "/" + name + ".mojo")
        assert_true(src.find("qumo_agent.") < 0, name + ": imports the agent package")
        assert_true(src.find("QA-E") < 0, name + ": names an agent error code")
        if name != "errors":
            assert_true(src.find("\"QM-E") < 0, name + ": a literal code instead of qumo.net.errors")


def test_the_agent_translates_at_the_boundary() raises:
    """The harness codes for network failures are defined from the stack's own, in one place."""
    var errors = _read(AGENT_DIR + "/core/errors.mojo")
    assert_true(errors.find("from qumo.net.errors import E_NETWORK as _NET_NETWORK, E_TLS_SETUP as _NET_TLS_SETUP") >= 0)
    assert_true(errors.find("def net_text(") >= 0 and errors.find("def from_net(") >= 0)


def test_libc_is_bound_once() raises:
    """Module libc exists once: the agent path only re-exports it."""
    var libc = _read(AGENT_DIR + "/native/libc.mojo")
    assert_true(libc.find("from qumo.net.libc import *") >= 0)
    assert_true(libc.find("external_call[") < 0, "a libc binding was added to the agent re-export; add it to qumo/net/libc.mojo")


def main() raises:
    test_the_agent_keeps_no_copy()
    test_sources_carry_no_agent_names()
    test_the_agent_translates_at_the_boundary()
    test_libc_is_bound_once()
    print("test_net_single_source: OK")
