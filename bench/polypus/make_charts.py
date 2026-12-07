"""Charts of a run_polypus.py result file (PNG and SVG).

    bench/.venv/bin/python bench/polypus/make_charts.py \
        --data bench/results/polypus/polypus_2026-12-03.jsonl --out bench/results/polypus/charts

  time_by_qubits : parse + run seconds against qubits, the three generated families, both tasks
  ratio          : Polypus time / QUMO time of every circuit against qubits, both tasks
  memory         : peak resident memory against qubits, the three generated families, both tasks
With --dist RESULTS.jsonl (run_distributed.py): shots_split, training, train_one_layer and train_p_optimal.
"""
import argparse
import collections
import json
import os
import sys

import altair as alt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "charts"))
import make_charts as mc  # noqa: E402 - registers and enables the shared theme

LABEL = {"qumo": "QUMO", "polypus": "Polypus"}
SCALE = alt.Scale(domain=["QUMO", "Polypus"], range=[mc.COLORS["QUMO"], "#D55E00"])
GENERATED = ["layered", "qft", "random"]
TASKS = ["sample", "statevector"]
TASK_TITLE = {"sample": "1000 shots", "statevector": "full state vector"}


def load(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    meta, rows = rows[0], [r for r in rows[1:] if r["status"] == "ok"]
    for r in rows:
        r["total_s"] = r["parse_s"] + r["run_s"]
        r["label"] = LABEL[r["sdk"]]
    return meta, rows


def time_by_qubits(rows, note):
    data = [{"family": r["family"], "task": TASK_TITLE[r["task"]], "qubits": r["qubits"], "s": r["total_s"], "sdk": r["label"]}
            for r in rows if r["family"] in GENERATED]
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("qubits:Q", title="qubits", scale=alt.Scale(domain=[12, 26]), axis=alt.Axis(values=list(range(12, 27, 2)))),
        y=alt.Y("s:Q", title="seconds (log scale)", scale=alt.Scale(type="log"),
                axis=alt.Axis(format="~g", values=[0.0001, 0.001, 0.01, 0.1, 1, 10])),
        color=alt.Color("sdk:N", scale=SCALE, legend=alt.Legend(title=None, orient="top")))
    return alt.layer(base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=45)).properties(
        width=230, height=200).facet(
        row=alt.Row("task:N", title=None, sort=list(TASK_TITLE.values())),
        column=alt.Column("family:N", title=None, sort=GENERATED)).properties(
        title=mc._title("Simulation time by circuit size", note))


def ratio(rows, note):
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["task"], r["circuit"])][r["sdk"]] = r
    data = [{"task": TASK_TITLE[t], "circuit": c, "qubits": v["qumo"]["qubits"],
             "ratio": v["polypus"]["total_s"] / v["qumo"]["total_s"],
             "set": "generated" if v["qumo"]["family"] in GENERATED else "QASMBench and Feynman"}
            for (t, c), v in by.items() if len(v) == 2]
    base = alt.Chart(alt.Data(values=data))
    pts = base.mark_point(filled=True, size=55, opacity=0.75).encode(
        x=alt.X("qubits:Q", title="qubits", scale=alt.Scale(domain=[1, 27])),
        y=alt.Y("ratio:Q", title="Polypus time / QUMO time (log scale)", scale=alt.Scale(type="log", domain=[0.1, 100]),
                axis=alt.Axis(values=[0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100], format="~g")),
        color=alt.Color("set:N", scale=alt.Scale(domain=["generated", "QASMBench and Feynman"], range=["#0072B2", "#999999"]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["circuit:N", "qubits:Q", alt.Tooltip("ratio:Q", format=".2f")])
    rule = base.mark_rule(color=mc.INK, strokeDash=[4, 3]).encode(y=alt.datum(1))
    return alt.layer(pts, rule).properties(width=380, height=280).facet(
        column=alt.Column("task:N", title=None, sort=list(TASK_TITLE.values()))).properties(
        title=mc._title("Per-circuit time ratio", note))


def memory(rows, note):
    best = {}
    for r in rows:
        if r["family"] not in GENERATED:
            continue
        k = (r["task"], r["label"], r["qubits"])
        best[k] = max(best.get(k, 0), r["rss_peak_mb"])
    data = [{"task": TASK_TITLE[t], "sdk": s, "qubits": q, "mb": v} for (t, s, q), v in best.items() if q >= 12]
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("qubits:Q", title="qubits", scale=alt.Scale(domain=[12, 26]), axis=alt.Axis(values=list(range(12, 27, 2)))),
        y=alt.Y("mb:Q", title="peak resident memory, MB (log scale)", scale=alt.Scale(type="log"),
                axis=alt.Axis(format="~g", values=[20, 50, 100, 200, 500, 1000, 2000, 5000])),
        color=alt.Color("sdk:N", scale=SCALE, legend=alt.Legend(title=None, orient="top")))
    return alt.layer(base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=45)).properties(
        width=380, height=240).facet(column=alt.Column("task:N", title=None, sort=list(TASK_TITLE.values()))).properties(
        title=mc._title("Peak memory by circuit size", note))


SERIES = ["QUMO, one call", "QUMO sample_split", "QUMO, loop of calls", "Polypus n_qpus"]
SERIES_SCALE = alt.Scale(domain=SERIES, range=["#999999", mc.COLORS["QUMO"], "#56B4E9", "#D55E00"])
TRAINERS = ["QUMO bfgs", "QUMO adam", "QUMO spsa", "Polypus DE", "Polypus PSO"]
TRAINER_SCALE = alt.Scale(domain=TRAINERS, range=[mc.COLORS["QUMO"], "#0072B2", "#56B4E9", "#D55E00", "#E69F00"])


def load_dist(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return rows[0], [r for r in rows[1:] if r["status"] == "ok"]


def shots_split(rows, note):
    name = {("qumo", "single"): SERIES[0], ("qumo", "split"): SERIES[1], ("qumo", "replicas"): SERIES[2], ("polypus", "n_qpus"): SERIES[3]}
    qpus = sorted({r["n_qpus"] for r in rows if r["suite"] == "shots"})
    data = []
    for r in rows:
        if r["suite"] != "shots":
            continue
        for k in (qpus if r["config"] == "single" else [r["n_qpus"]]):  # one call does not depend on the QPU count
            data.append({"qubits": f"{r['nodes']} qubits", "qpus": k, "ms": 1e3 * r["seconds"], "series": name[(r["sdk"], r["config"])]})
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("qpus:Q", title="simulated QPUs (log scale)", scale=alt.Scale(type="log", base=2), axis=alt.Axis(values=qpus, format="d")),
        y=alt.Y("ms:Q", title="milliseconds (log scale)", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g")),
        color=alt.Color("series:N", scale=SERIES_SCALE, legend=alt.Legend(title=None, orient="top")),
        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=SERIES, range=[[4, 3], [1, 0], [2, 2], [1, 0]]), legend=None))
    return alt.layer(base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=45)).properties(width=190, height=220).facet(
        column=alt.Column("qubits:N", title=None, sort=[f"{n} qubits" for n in sorted({r["nodes"] for r in rows if r["suite"] == "shots"})])
    ).resolve_scale(y="independent").properties(title=mc._title("8192 shots split over simulated QPUs", note))


def training(rows, note):
    groups = collections.defaultdict(list)
    for r in rows:
        if r["suite"] != "train_b" or r["config"] == "DE+callable":
            continue
        label = "QUMO " + r["config"] if r["sdk"] == "qumo" else "Polypus " + r["config"].split("+")[0]
        groups[(r["nodes"], label)].append(r)
    data = []
    for (n, label), rs in groups.items():
        ratios, secs = sorted(r["ratio"] for r in rs), sorted(r["seconds"] for r in rs)
        data.append({"nodes": n, "trainer": label, "ratio": ratios[len(ratios) // 2], "lo": ratios[0], "hi": ratios[-1],
                     "seconds": secs[len(secs) // 2]})
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("nodes:Q", title="graph nodes = qubits = layers", scale=alt.Scale(domain=[4, 12]), axis=alt.Axis(values=sorted({d["nodes"] for d in data}))),
        color=alt.Color("trainer:N", scale=TRAINER_SCALE, legend=alt.Legend(title=None, orient="top")))
    quality = alt.layer(
        base.mark_rule(strokeWidth=1.5, opacity=0.6).encode(y=alt.Y("lo:Q", title="approximation ratio (median, min to max)", scale=alt.Scale(domain=[0.7, 1.0])), y2="hi:Q"),
        base.mark_line(strokeWidth=2).encode(y="ratio:Q"), base.mark_point(filled=True, size=45).encode(y="ratio:Q")).properties(width=380, height=260)
    speed = alt.layer(base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=45)).encode(
        y=alt.Y("seconds:Q", title="training seconds (median, log scale)", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g"))).properties(width=380, height=260)
    return alt.hconcat(quality, speed).properties(title=mc._title("QAOA MaxCut training, the setup of Polypus' max_cut_qaoa.py", note))


def one_layer(rows, note):
    """train_a: seconds per trainer (Polypus on one QPU; its time does not change with the QPU count)."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r["suite"] == "train_a" and (r["sdk"] == "qumo" or r["n_qpus"] == 1):
            label = "QUMO " + r["config"] if r["sdk"] == "qumo" else "Polypus DE, " + ("Python cost" if "callable" in r["config"] else "Ising cost")
            groups[(label, NAME_OF[r["sdk"]])].append(r)
    data = []
    for (label, sdk), rs in groups.items():
        secs, ratios = sorted(r["seconds"] for r in rs), sorted(r["ratio"] for r in rs)
        data.append({"trainer": label, "sdk": sdk, "seconds": secs[len(secs) // 2],
                     "text": f"{secs[len(secs) // 2]:.3f} s, ratio {ratios[len(ratios) // 2]:.3f}"})
    order = [d["trainer"] for d in sorted(data, key=lambda d: d["seconds"])]
    base = alt.Chart(alt.Data(values=data))
    y = alt.Y("trainer:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=13, labelLimit=260))
    bars = base.mark_bar(cornerRadiusEnd=3, height=24).encode(
        y=y, x=alt.X("seconds:Q", title="training seconds (median of 3 seeds)", scale=alt.Scale(domain=[0, 1.45 * max(d["seconds"] for d in data)])),  # room for the labels
        color=alt.Color("sdk:N", scale=SCALE, legend=alt.Legend(title=None, orient="top")))
    text = base.mark_text(align="left", dx=6, fontSize=12, color=mc.INK).encode(y=y, x="seconds:Q", text="text:N")
    return alt.layer(bars, text).properties(width=520, height=210, title=mc._title("Training the 12-node, one-layer QAOA", note))


def optimum(rows, note):
    groups = collections.defaultdict(list)
    for r in rows:
        if r["suite"] == "train_b" and r["config"] != "DE+callable":
            label = "QUMO " + r["config"] if r["sdk"] == "qumo" else "Polypus " + r["config"].split("+")[0]
            groups[(r["nodes"], label)].append(r["p_opt"])
    data = [{"nodes": n, "trainer": t, "p": sorted(v)[len(v) // 2]} for (n, t), v in groups.items()]
    base = alt.Chart(alt.Data(values=data)).encode(
        x=alt.X("nodes:Q", title="graph nodes = qubits = layers", scale=alt.Scale(domain=[4, 12]), axis=alt.Axis(values=[4, 6, 8, 10, 12])),
        y=alt.Y("p:Q", title="probability of sampling a maximum cut", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("trainer:N", scale=TRAINER_SCALE, legend=alt.Legend(title=None, orient="top")))
    return alt.layer(base.mark_line(strokeWidth=2), base.mark_point(filled=True, size=45)).properties(
        width=520, height=280, title=mc._title("Chance that one shot of the trained circuit is optimal", note))


NAME_OF = {"qumo": "QUMO", "polypus": "Polypus"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--dist", help="result file of run_distributed.py: charts shots_split and training")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dist:
        meta, rows = load_dist(a.dist)
        env = f"QUMO {meta['qumo']}, Polypus {meta['polypus']}, {meta['cpu']}"
        mc.save(shots_split(rows, f"One-layer QAOA circuit. Lower is faster. The loop of calls is what QUMO needed before sample_split. {env}."), a.out, "shots_split")
        mc.save(training(rows, f"Exact expected cut of the trained circuit / maximum cut, 3 seeds. Polypus trains on 10000 shots, QUMO on the exact state. {env}."), a.out, "training")
        mc.save(one_layer(rows, f"Setup of Polypus' infraestructures.py. Ratio = exact expected cut / maximum cut (36). Lower is faster. {env}."), a.out, "train_one_layer")
        mc.save(optimum(rows, f"Setup of Polypus' max_cut_qaoa.py, exact probability from the trained circuit, median of 3 seeds. {env}."), a.out, "train_p_optimal")
    if not a.data:
        return
    meta, rows = load(a.data)
    env = f"QUMO {next(r['version'] for r in rows if r['sdk'] == 'qumo')}, Polypus {meta['polypus']}, {meta['cpu']}, fp64, default threads"
    mc.save(time_by_qubits(rows, f"Parse + run, median of {meta['reps']} repetitions. Lower is faster. {env}."), a.out, "time_by_qubits")
    mc.save(ratio(rows, f"One point per circuit. Above the dashed line QUMO is faster. {env}."), a.out, "ratio")
    mc.save(memory(rows, f"Generated families, largest worker process at each size; the state-vector task holds the returned NumPy arrays. {env}."), a.out, "memory")


if __name__ == "__main__":
    main()
