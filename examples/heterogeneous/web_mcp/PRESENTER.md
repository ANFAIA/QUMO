# Talk script: December 8 (10 minutes)

**The one idea:** QUMO is one tool an AI can drive end to end. The AI writes and checks, the compiler fits the circuit to any chip, error correction is built in, and a person decides what runs on hardware.

Each act shows a different part of QUMO:

| Act | Script | QUMO capability | Time |
|---|---|---|---|
| 1 | GHZ | AI-native: tools over MCP, errors a model can act on | 3 min |
| 2 | Quantum adder | Hardware-neutral compiler; noisy runs with a human gate | 4 min |
| 3 | Error correction | QEC built in: codes, noise, decoder | 2 min |

Read numbers from the screen, not from this page: they can change with the QUMO version and the platform.

## Before the day

- [ ] On the presentation laptop: `make setup setup-py cli py`, then `bench/.venv/bin/python examples/heterogeneous/web_mcp/web_mcp_demo.py --check` ends with `ALL CHECKS PASSED`.
- [ ] Rehearse acts 1 to 3 with Wi-Fi off, with a timer.
- [ ] A live model is optional. If you use one, rehearse your exact prompt with that exact model, more than once. Each request costs money with OpenRouter.
- [ ] Real hardware is optional. If you use it, run one job end to end days before and keep its job id. Check the page's note about qubits used again after measurement.

## Setup on stage

Browser zoom 125 to 150 %, light or dark with the theme button, one terminal with the server running. **Who writes the code** set to *Recorded demo*. Use the **Clear** buttons between acts.

## Act 1 · The AI fixes its own mistake (3 min)

| Do | Say |
|---|---|
| Point at the header and the traffic panel; open `tools/list` | MCP is a standard way to give an AI tools. QUMO ships its own server. This is everything the AI knows about QUMO. |
| Script **1 · GHZ** → *Generate* | Watch the red line. The AI used a gate that does not exist. QUMO answers with a code and a hint, not a crash. |
| Wait for the indigo lines | It reads the hint, fixes the gate and runs. Errors are data a model can act on. |
| Show the circuit and the counts; open one `tools/call` | Three entangled qubits: only 000 and 111. Everything that crossed the protocol is on the right. |

## Act 2 · One circuit, any chip (4 min)

| Do | Say |
|---|---|
| *Clear*, script **2 · Quantum adder** → *Generate* | 11 + 14 on 10 qubits. You can check the answer yourselves: 25, every time on the ideal simulator. |
| Step 2: heavy-hex, *Transpile* | Real chips connect only neighbours and have their own gates. Follow the three stages: original, hardware native gates, optimized. Translation makes it much bigger; optimization wins part back. |
| Change the chip to trapped ions, *Transpile* | Same circuit, another kind of machine: every pair is connected, so no SWAPs and far fewer gates. No vendor is a default in QUMO. |
| Back to heavy-hex, method **Maximum search**, *Transpile* | It tries 19 compilations, heuristic and AI, and keeps the one with the fewest 2-qubit gates. Name any trade-off the page shows. The indigo line is an output check on the simulator. |
| Step 3: `fake_torino` → *Review plan* → *Run*; scroll to **Result explanation** | A plan first, then the run: the AI has no tool for this button. With noise, 25 is still the most common answer, but far from always. |

## Act 3 · Error correction (2 min)

| Do | Say |
|---|---|
| *Clear*, script **3 · Error correction** → *Generate* | No circuit to write: the experiment is built into QUMO. The AI asks for six measurements. |
| Point at the blue line | Good qubits: each bigger code makes fewer errors. Error correction is winning. |
| Point at the orange line | Noisy qubits: a bigger code is worse. Between the two is the threshold. That is why hardware has to get below it before adding qubits pays off. |
| Point at the table's time column | Each point is 20 000 simulated experiments, decoded, in a fraction of a second. |

**Close (30 s):** one binary did all of this: AI interface, compiler for any chip, simulators, error correction. It is a research project, and you can try it today with the command on the README.

## Swaps and extras

| If | Then |
|---|---|
| General audience | Replace act 2's first row with **Optional · Shor**: it factors 15. Say that half the shots give 3 × 5, then show the cost card. Keep the compile and run rows. |
| Business audience | After act 2, **Optional · Portfolio**: two of Microsoft, Google, Amazon and Anthropic. Say first that the figures are made up and Anthropic is not traded. Point at the VQE line that stops at −8.10: the AI notices a local minimum and runs it again. Then the table: the best pair is not the two highest returns. |
| Someone asks about AI in the compiler | **Optional · Teleportation**, heavy-hex, *Standard* then *AI hybrid*: here the AI passes cut the 2-qubit gates. On the adder they do not, and the page says so. The compiler keeps an AI proposal only when it is verified and cheaper. |
| You want a live model | Switch to *My prompt*, press an example button or type, *Generate*. Say that this one is live. |
| You want real hardware | Start with `--allow-hardware --max-cost 30`. *Remote service*, review the plan, type the backend name. Submit early: queues take minutes to hours. Or show the job you ran beforehand and say so. |

The same server works in an AI client:

```bash
claude mcp add qumo -- /absolute/path/to/QUMO/build/qumo mcp
```

## If something fails

| Problem | Fallback |
|---|---|
| No network, or the live model is slow | *Recorded demo*. Say that it is recorded. |
| Remote queue or credential error | `fake_torino`. |
| `QM-E954` at step 3 | The circuit uses `if` on a measured bit: use a recorded script. |
| Port in use | `--port 8818` |

## What not to claim

- **"Optimal" compilation.** Maximum search is the best of the 19 it tried.
- **That AI beat the heuristics** unless the page says its proposal was kept.
- **Vendor rankings.** The offline targets are noise models, not today's machines.
- **Real error correction.** Act 3 is a simulation with a simple noise model.
- **Investment advice or market insight** (portfolio). The figures are illustrative, Anthropic shares are not publicly traded, and six choices need no quantum computer.
- **A threat to encryption** (Shor). 15 is a teaching size and its multiplication circuit is built by hand. A published estimate for RSA-2048 is under a million noisy qubits running for under a week (Gidney, 2025, [arXiv:2505.15917](https://arxiv.org/abs/2505.15917)).

## Likely questions

- **Is the AI running things on quantum hardware?** No. It writes, checks and runs simulations. A person submits.
- **Was that a live model?** Answer from the label on screen: *RECORDED SCRIPT* or *MODEL*.
- **Why trust the circuit?** The parser and simulator check it, the compiled version is compared with the original, and you can read the code. That shows what it does in simulation, not that it is what you meant.
- **Which hardware does QUMO support?** IBM Quantum, Quantinuum, IonQ's simulator, qBraid and SpeQtrum through one plugin. Say that real submissions were tested offline only, unless you ran one yourself.
