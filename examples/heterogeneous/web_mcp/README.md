# QUMO over MCP, in a web page

A page in which an AI drives QUMO through its MCP server, in three steps:

1. **Ask and simulate.** A language model calls QUMO's MCP tools: it writes a circuit, checks it and runs it, or runs an error-correction experiment. Every JSON-RPC message is shown live, including the coded error (`QM-E510`) that lets the model fix its own mistake.
2. **Compile.** `qumo_transpile` maps the circuit to heavy-hex, a grid, trapped ions or neutral atoms.
3. **Run on a service.** The `qumo_hardware` plugin plans, shows the cost, and runs only when a person says so.

## The demos

The recorded scripts are in the order of the talk. Each shows a different part of QUMO:

| Script | Shows |
|---|---|
| 1 · GHZ | The AI loop: a wrong gate comes back as `QM-E510` with a hint, and the script fixes it |
| 2 · Quantum adder (11 + 14, 10 qubits) | The compiler on a large circuit: chips, stages, methods; then a noisy run |
| 3 · Error correction | `qumo_qec_memory`: surface-code logical error against distance, below and above the threshold. No circuit, so steps 2 and 3 do not apply |
| Optional · Portfolio | An optimisation: pick two of Microsoft, Google, Amazon and Anthropic with QAOA, checked with `qumo_expectation`, `qumo_vqe` (which first stops in a local minimum) and by trying every pair. Illustrative figures, not market data |
| Optional · Shor (factor 15) | A known algorithm, its classical step, and `qumo_estimate_resources` for its error-corrected cost |
| Optional · Teleportation | A small circuit where the AI compiler passes cut the 2-qubit gates |

The talk script is in [PRESENTER.md](PRESENTER.md).

## Run it

From the repository root:

```bash
make setup setup-py cli py
bench/.venv/bin/python examples/heterogeneous/web_mcp/web_mcp_demo.py
```

Open <http://127.0.0.1:8808/> (`--port` changes it). The default mode needs no network and no account.

## Who writes the code

Write a prompt in step 1 and a live model answers it with QUMO's tools: a circuit in OpenQASM, an error-correction experiment, or a cost estimate. The code appears below, in the same section, where you can edit it. The server detects at start what is available and prints it.

| Mode | Needs | What happens |
|---|---|---|
| My prompt → OpenRouter | `OPENROUTER_API_KEY` exported before starting | Default model `anthropic/claude-opus-5.5`; type any other id with tool calling in the page (or `--openrouter-model`). Your prompt, the tool descriptions and the tool results are sent to OpenRouter. Each request costs money; nothing is sent until you press *Generate*. |
| My prompt → local model | a running Ollama with a tool-calling model (`ollama pull <model>`) | Stays on your machine. `--ollama-url` points to another OpenAI-compatible server. |
| Recorded demo | nothing | The scripts above. The model's choices are written down in `scenarios.py`; MCP calls and results are real. The page labels every such line. It cannot answer your own prompt. |

Model replies are rendered from Markdown (headings, lists, tables, emphasis, code). The renderer only creates elements and text, so HTML or links in a reply stay as visible text.

## What each step shows

**Step 1.** The code, the drawing and the counts appear under the request, with the simulation time on the log line. Two kinds of result get their own display:

- **Error correction.** Each `qumo_qec_memory` result is added to a chart of logical error rate against code distance (log scale, Wilson intervals), one line per physical error rate, with a sentence per line that says whether it falls or rises beyond its statistical error, and a table. It works for a live model too. The page limits such a call to distance 11, 25 rounds and 200 000 shots (`LIMITS` in `agent.py`), because the MCP server has one thread.
- **Cost estimate.** A `qumo_estimate_resources` result becomes a card: the circuit as written, on a noisy device, and error-corrected (logical and physical qubits, code distance, T factories, runtime). It is a model, not a measurement.

**Step 2.** Compilation methods (`optimize.py`): standard heuristic (level 2), maximum heuristic (level 3), **AI hybrid** (AI level 3: learned routing and verified resynthesis, in a portfolio with level 3), or **maximum search**, which keeps the best of 19 level-3 and AI compilations over 8 seeds (fewest 2-qubit gates, then CX layers, depth, gates).

- The page compares the choice with the standard preset, says when something got worse, and says whether the AI router's proposal was kept. The search is the best of what it tried, not an optimality proof. The AI passes keep a proposal only when it is verified and cheaper, so on some circuits they change nothing.
- **Output check:** the compiled circuit's ideal output distribution is compared with the original's. It is a sampling test of the measured outcomes, not a unitary proof. Unused chip qubits are dropped and measurements deferred so it runs quickly. The page also says when the output uses a qubit again after measuring it, which routing may do and which needs mid-circuit measurement on a device.
- **Chart:** summary cards and a chart show depth, CX layers (2-qubit depth) and 2-qubit gates for the original circuit and after every compiler pass (from the tool's `report.passes`). Steps that change nothing are faded and can be hidden; a row shows the pass note on hover or focus.
- **Stages:** original, **hardware native gates** (just translated for the chip, before the clean-up passes) and optimized, each with its circuit and gate counts. For the middle one the page calls `qumo_transpile` again with the pipeline cut after `basis` (`stages.py`), and shows it only if its numbers equal that row of the full report.

**Step 3.** See "Where it runs" and "Result explanation" below.

**Shor.** `shor.py` builds the order-finding circuit and does the classical step (continued fractions, then gcd). The page's result explanation applies that step to the counts of whatever target ran it: the share of shots that give 3 × 5 on their own, against about 50% on a perfect machine and 12.5% for random values. The multiplications mod 15 are hand-built (the self-test checks them on every input): this shows how the algorithm works and is no step towards breaking encryption.

**Portfolio.** `portfolio.py` turns "which two of four stocks give the best return for their risk" into a cost of Z and ZZ terms (score = return minus risk aversion × variance, plus a penalty unless exactly two are chosen) and builds a QAOA circuit of depth 2 whose angles were searched before the demo. The figures are made up: the demo has no market-data tool, and Anthropic is not listed on a stock exchange. On the ideal simulator about 60% of the shots are the best pair; the result explanation reads the portfolio from the counts of whatever target ran it. Six choices are trivial for a laptop, so this shows the method, not an advantage, and it is not investment advice.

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

* The model gets eleven tools, each marked read-only by the server (`ALLOWED_TOOLS` in `agent.py`). A call to anything else is refused and shown. No MCP tool submits jobs.
* The server listens on `127.0.0.1` only. It refuses a foreign `Host` or `Origin`, needs a per-run token, and sends a Content-Security-Policy. Model and provider text is shown as text, never as HTML. The page loads the qumostack.com typefaces from Google Fonts when it has a network; offline it uses the system's fonts and works the same.
* Do not expose the port to a network or through a tunnel: there is no user authentication.

## Check it

```bash
bench/.venv/bin/python examples/heterogeneous/web_mcp/web_mcp_demo.py --check
```

It drives the real MCP server and HTTP server with offline targets: the five scripts, the compilation methods, noisy runs, the refusals, and the live-model loop against a stand-in endpoint on loopback. It does **not** call a real language model or a remote service.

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
| `portfolio.py` | the portfolio choice: illustrative figures, cost as a Pauli sum, QAOA circuit, check by trying every pair |
| `optimize.py` | compilation methods, the multi-seed search and the output check |
| `stages.py` | the hardware-native intermediate circuit and gate counts |
| `explain.py` | the result explanation: computed comparison, and the prompt for the AI one |
| `checks.py` | the `--check` self-test |
