"""Native HTTP/1.1 + TLS client (OpenSSL 3 loaded at run time): libc bindings, sockets, TLS,
URLs, HTTP/1.1, the URL guard and SSE.

This is the one implementation. The hardware clients (`plugins/hardware/native`) and the
agent harness (`agents/mojo`) import it. Errors carry the codes of `qumo/net/errors.mojo`
(QM-E959 network failure, QM-E951 TLS setup); the harness reports them under its own codes
by translating where it catches them (`net_text` in `agents/mojo/qumo_agent/core/errors.mojo`).
`tests/test_net_single_source.mojo` (part of `make test`) keeps a second copy from appearing.
"""
