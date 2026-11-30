# Talk script: December 8 (about 10 minutes)

**The one idea:** AI writes the circuit, QUMO checks and compiles it, a person decides where it runs.

## Before the day

- [ ] On the presentation laptop: `make setup setup-py cli py`, then `... web_mcp_demo.py --check` ends with `ALL CHECKS PASSED`.
- [ ] Rehearse the five recorded scripts with Wi-Fi off. The adder and Shor each add about two minutes: all of them do not fit in 10. Suggested: GHZ for the AI fixing its mistake, then **either** the adder (compiler work) **or** Shor (the algorithm people have heard of).
- [ ] Decide whether to show a live model. If so, rehearse with that exact model: tool calling quality varies a lot, and none has been tested with this page yet.
- [ ] Decide whether to show real hardware. If so, run one job end to end days before, and note the queue time. Keep that job id.

## On the day

Browser zoom 125-150 %, theme button for the projector, one terminal with the server already running. Between rehearsals, use the **Clear** buttons (traffic and each section) to start from an empty page.

| Min | Do | Say |
|---|---|---|
| 0-1 | Show the header: server name, 24 tools | MCP is a standard way to give a model tools. QUMO ships its own server: `qumo mcp`. |
| 1-2 | Open `tools/list` in the traffic panel | This is all the model learns about QUMO: names, descriptions, argument schemas. The page offers it seven read-only ones. |
| 2-4 | **Recorded demo**, script **GHZ** → *Generate* | Watch the red line: QUMO answers `QM-E510` with a hint. Errors are data the model can act on. Then it fixes the gate and runs. |
| 4 | Optional: switch to **My prompt**, type a request from the audience → *Generate* | This one is live: the model has not seen it before. |
| 4-5 | Show circuit and counts; open one `tools/call` | Only 000 and 111. The page shows exactly what crossed the protocol. |
| 5-6 | Compile for heavy-hex, then trapped ions; hover the rows of the chart | Same circuit, different native gates and connectivity. No vendor is the default. Follow the three stages (original, **hardware native gates**, optimized) and open the circuit at each: routing and native translation add cost, later passes remove some. Do not promise the final circuit is smaller than the original. For a visible SWAP, use the teleport script on heavy-hex, then on ions. |
| 5-6 | **The big one:** recorded script **Quantum adder** → *Generate*, then compile for heavy-hex, and again for trapped ions | 11 + 14: anyone can check the answer is 25. On heavy-hex the compiler turns about 50 gates into about 700 native gates and then brings them down to about 500, adding SWAPs to bring qubits together. On trapped ions every pair is connected: no SWAPs, about 100 gates. Read the exact numbers from the screen. |
| 6 | Same adder, heavy-hex: choose **Maximum search** → *Transpile* | The compiler tries 19 ways, heuristic and AI, and keeps the cheapest in 2-qubit gates, the gates that add most noise. Read the percentages from the screen and name any trade-off the page shows. The green line is an output check on the simulator. |
| 6 | Optional: teleport script, **AI hybrid** on heavy-hex | Here the learned router wins: fewer 2-qubit gates than the standard preset. On the big adder it does not, and the page says so. Say that the AI proposes and the compiler only keeps what is verified and cheaper. Do not call any result optimal. |
| 6-8 | Then run it on **fake_torino** and on the ion emulator | Is 25 still the most common answer? It is, but much less often on the circuit with more gates. These are noise models, not vendor rankings. |
| 6-8 | Target **fake_torino** → *Review plan* → *Run* | First a plan with the cost, then execution. Now there is noise. This is a snapshot of an IBM chip running on this laptop. |
| 8 | Scroll to **Result explanation** | The page compares the run with the ideal circuit: how far apart they are, and whether chance alone could explain it. These are computed numbers. *Explain with AI* adds a model's reading of them: say which is which. |
| 8-9 | Same circuit on the trapped-ion emulator | Compare the wrong outcomes. These are noise models, not measurements of real machines: do not rank vendors with them. |
| 9-10 | Select **Remote service** | The AI has no tool for this button. Remote runs are off unless the server was started to allow them, and need the backend name typed. |

## Optional: Shor (about 3 minutes)

1. **Recorded demo → Shor's algorithm** → *Generate*. Say: factoring becomes finding how often a pattern repeats. The quantum computer finds a hint about that period; a normal computer turns it into factors.
2. Show the table: two of the four values give 3 × 5, two fail. Failing is normal; you repeat.
3. Compile for heavy-hex, then run on `fake_torino`. Scroll to **Shor: the factors of 15 from this run**: read the share of shots that succeed and compare it with 50% (perfect) and 12.5% (random).
4. Say clearly: 15 is a teaching size, the multiplication circuit is built for 15, and this does not threaten any real encryption.

## Optional: real hardware

Start with `--allow-hardware --max-cost 30`. Choose *Remote service*, enter your provider and backend, review the plan, type the backend name, run. Queues can take minutes or hours, so submit early in the talk and come back with *Check the job result*, or show the job you ran beforehand and say that it is from beforehand.

## Optional: the same server in an AI client

```bash
claude mcp add qumo -- /absolute/path/to/QUMO/build/qumo mcp
```

Then ask in the client: "Use the qumo tools to build a Bell pair and show me the counts."

## If something fails

| Problem | Fallback |
|---|---|
| No network, or the live model is slow | Switch **Who writes the code** to *Recorded demo*. Say that it is recorded. |
| Remote queue or credential error | Switch to `fake_torino`. |
| `QM-E954` at step 3 | The circuit uses `if` on a measured bit. Use the teleport script's deferred form. |
| Port in use | `--port 8818` |

## Likely questions

- **Is the AI executing on quantum hardware?** No. It writes and checks circuits. A person submits.
- **Was that a live model?** Answer from the label on screen.
- **Why trust the circuit?** The parser and simulator check it, and you can read the QASM. That shows it is valid and what it does in simulation, not that it is what you meant.
