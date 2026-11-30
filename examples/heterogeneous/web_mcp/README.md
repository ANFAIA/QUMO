# QUMO over MCP, in a web page

A page that goes from one sentence to an executed circuit:

1. **Ask and simulate.** A language model writes the circuit by calling QUMO's MCP tools; the code, the drawing and the counts from `build/qumo mcp` appear in the same section. Every JSON-RPC message is shown live, including the coded error (`QM-E510`) that lets the model fix its own mistake.
2. **Compile.** `qumo_transpile` maps the circuit to heavy-hex, a grid, trapped ions or neutral atoms, with a choice of method (`optimize.py`): standard heuristic (level 2), maximum heuristic (level 3), **AI hybrid** (AI level 3: learned routing and verified resynthesis, in a portfolio with level 3), or **maximum search**, which keeps the best of 19 level-3 and AI compilations over 8 seeds (fewest 2-qubit gates, then CX layers, depth, gates). The page compares the choice with the standard preset, says when something got worse, says whether the AI router's proposal was kept, and compares the compiled circuit's ideal output distribution with the original's (a sampling test of the measured outcomes, not a unitary proof; unused chip qubits are dropped and measurements deferred so it runs quickly). It also says when the output uses a qubit again after measuring it, which routing may do and which needs mid-circuit measurement on a device. The search is the best of what it tried, not an optimality proof, and the AI passes keep a proposal only when it is verified and cheaper, so on some circuits they change nothing. Summary cards and a chart show depth, CX layers (2-qubit depth) and 2-qubit gates for the original circuit and after every compiler pass (from the tool's `report.passes`); steps that change nothing are faded and can be hidden, and a row shows the pass note on hover or focus. Three stages are marked: **original**, **hardware native gates** (just translated for the chip, before the clean-up passes) and **optimized**; you can read the circuit and its gate counts at each. For the middle one the page calls `qumo_transpile` again with the pipeline cut after `basis` (`stages.py`), and shows it only if its numbers equal that row of the full report.
3. **Run on a service.** The `qumo_hardware` plugin plans, shows the cost, and runs only when a person says so.

The talk script is in [PRESENTER.md](PRESENTER.md).

## Run it

From the repository root:

```bash
make setup setup-py cli py
bench/.venv/bin/python examples/heterogeneous/web_mcp/web_mcp_demo.py
```

Open <http://127.0.0.1:8808/> (`--port` changes it). The default mode needs no network and no account.

## Who writes the code

Write a prompt in step 1 and a live model turns it into OpenQASM, using QUMO's tools. The code appears below, in the same section, where you can edit it. The server detects at start what is available and prints it.

| Mode | Needs | What happens |
|---|---|---|
| My prompt → OpenRouter | `OPENROUTER_API_KEY` exported before starting | Default model `anthropic/claude-opus-5.5`; type any other id with tool calling in the page (or `--openrouter-model`). Your prompt, the tool descriptions and the tool results are sent to OpenRouter. Each request costs money; nothing is sent until you press *Generate*. |
| My prompt → local model | a running Ollama with a tool-calling model (`ollama pull <model>`) | Stays on your machine. `--ollama-url` points to another OpenAI-compatible server. |
| Recorded demo | nothing | Five scripts: GHZ (with a mistake and its fix), Grover, teleportation, a **quantum adder** (11 + 14 on 10 qubits) that gives the compiler a large circuit, and **Shor's algorithm** factoring 15 (a = 7, 8 qubits). The model's choices are written down in `scenarios.py`; MCP calls and results are real. The page labels every such line. It cannot answer your own prompt. |

Model replies are rendered from Markdown (headings, lists, tables, emphasis, code). The renderer only creates elements and text, so HTML or links in a reply stay as visible text.

**Shor.** `shor.py` builds the order-finding circuit and does the classical step (continued fractions, then gcd). The page's result explanation applies that step to the counts of whatever target ran it: the share of shots that give 3 × 5 on their own, against about 50% on a perfect machine and 12.5% for random values. The multiplications mod 15 are hand-built (the self-test checks them on every input): this shows how the algorithm works and is no step towards breaking encryption.

**Clear buttons.** The traffic panel and each section have their own. Clearing section 1 also removes the compile and run results, since they belong to that circuit. A queued remote job survives edits and other clears; clearing section 3 asks for a second click first, and never cancels the job at the provider.

**Result explanation.** After a run in step 3, the page compares the counts with QUMO's noiseless simulation of the same circuit: total variation distance, the distance that finite shots alone would give, the most likely outcome, outcomes the ideal circuit never produced, and a table. This is computed in `explain.py` with no model. **Explain with AI** (shown when a live mode is ready; with OpenRouter it costs money) sends your request, the circuit and those numbers to the model, with no tools. Its text is a model's reading of the numbers, so check it against the table.

While a request runs, a spinner shows what is happening, with the elapsed time and a transcript of every function call and its result. With a live model the reply is streamed (`"stream": true`), so a call appears as the model writes it; the recorded demo shows each call and result but no model typing, because there is no model. The page waits 0.6 s between steps so an audience can read them.

The page preselects a live mode when one is available. The key stays in the server process and never reaches the browser.

## Where it runs

| Target | Leaves the computer | Cost |
|---|---|---|
| `ibm` / `fake_torino` | no: snapshot of the chip, Aer noise | free |
| QUMO noisy emulators (grid, trapped ions) | no | free |
| Remote service | yes | your provider's quota or price |

For a remote service, set up the account yourself before the talk, as described in [docs/HARDWARE_PLUGINS.md](../../../docs/HARDWARE_PLUGINS.md) (the page never asks for a credential), then start the server with `--allow-hardware`. `--max-cost` caps each job (IBM: QPU seconds, default 30). The page submits only after you review the plan and type the backend name. It does not wait in the queue: use **Check the job result**.

Provider and backend are free text, so any provider of the plugin (`ibm`, `ionq`, `quantinuum`, `qbraid`, ...) can be chosen. Install that provider's extra first; some need `--client python` features that this page does not expose.

## Safety

* The model gets seven tools, each marked read-only by the server (`ALLOWED_TOOLS` in `agent.py`). A call to anything else is refused and shown. No MCP tool submits jobs.
* The server listens on `127.0.0.1` only. It refuses a foreign `Host` or `Origin`, needs a per-run token, and sends a Content-Security-Policy. Model and provider text is shown as text, never as HTML.
* Do not expose the port to a network or through a tunnel: there is no user authentication.

## Check it

```bash
bench/.venv/bin/python examples/heterogeneous/web_mcp/web_mcp_demo.py --check
```

It drives the real MCP server and HTTP server with offline targets: the three scripts, noisy runs, the refusals, and the live-model loop against a stand-in endpoint on loopback. It does **not** call a real language model or a remote service.

## Limitations

* The hardware plugins export through OpenQASM 2, which cannot express a condition on one bit of a wider register. QUMO simulates mid-circuit measurement with `if`, but such a circuit fails at step 3 with `QM-E954`. The teleportation script therefore uses deferred measurement, and the model is told to do the same.
* Calling the compiler extension (`qumo_py`) from successive threads crashes Python. Each plan or run therefore happens in its own process.
* `fake_torino` is a stored calibration snapshot, not today's chip.

## Files

| File | Role |
|---|---|
| `web_mcp_demo.py` | entry point and options |
| `server.py`, `index.html` | loopback web server and page |
| `mcp_client.py` | MCP over stdio, standard library only |
| `agent.py`, `scenarios.py` | the tool-calling loop and the recorded decisions |
| `hardware.py` | plan, human gate, run, in an isolated process |
| `shor.py` | Shor for N = 15: circuit and classical post-processing |
| `optimize.py` | compilation methods, the multi-seed search and the output check |
| `stages.py` | the hardware-native intermediate circuit and gate counts |
| `explain.py` | the result explanation: computed comparison, and the prompt for the AI one |
| `checks.py` | the `--check` self-test |
