# Talk script: December 8 (about 10 minutes)

**The one idea:** AI writes the circuit, QUMO checks and compiles it, a person decides where it runs.

## Before the day

- [ ] On the presentation laptop: `make setup setup-py cli py`, then `... web_mcp_demo.py --check` ends with `ALL CHECKS PASSED`.
- [ ] Rehearse the three recorded scripts with Wi-Fi off.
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
| 6-8 | Target **fake_torino** → *Review plan* → *Run* | First a plan with the cost, then execution. Now there is noise. This is a snapshot of an IBM chip running on this laptop. |
| 8 | Scroll to **Result explanation** | The page compares the run with the ideal circuit: how far apart they are, and whether chance alone could explain it. These are computed numbers. *Explain with AI* adds a model's reading of them: say which is which. |
| 8-9 | Same circuit on the trapped-ion emulator | Compare the wrong outcomes. These are noise models, not measurements of real machines: do not rank vendors with them. |
| 9-10 | Select **Remote service** | The AI has no tool for this button. Remote runs are off unless the server was started to allow them, and need the backend name typed. |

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
