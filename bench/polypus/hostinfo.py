"""What the two Polypus harnesses record about the machine and the build they measure.

A timing is only worth what the machine was doing besides it, and a result only describes the source if the
extension was built from it. Both are recorded with the data so that the report can say so:
  * `other_cpu_pct()`: CPU use of every other process, in percent of one core, sampled between measurements (no
    worker is running then). A desktop in light use shows about one core; over BUSY_SHARE of the cores the run is flagged.
  * `stale_extension()`: the newest tracked Mojo source that is younger than build/qumo_py.so, or "".
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXTENSION = os.path.join(ROOT, "build", "qumo_py.so")
BUSY_SHARE = 0.15  # other processes using over this share of the cores: the machine is not idle


def other_cpu_pct():
    """Sum of %CPU over all processes but this one and its children (`ps`; a recent average per process)."""
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,pcpu="], capture_output=True, text=True).stdout
    me, total = os.getpid(), 0.0
    for line in out.splitlines():
        f = line.split()
        if len(f) == 3 and int(f[0]) != me and int(f[1]) != me:
            total += float(f[2].replace(",", "."))
    return round(total, 1)


def stale_extension():
    """Path of the newest Mojo source of the extension that is newer than build/qumo_py.so ("" when none)."""
    if not os.path.exists(EXTENSION):
        return "build/qumo_py.so (missing)"
    built = os.path.getmtime(EXTENSION)
    files = subprocess.run(["git", "-C", ROOT, "ls-files", "qumo/*.mojo", "python/*.mojo", "plugins/*.mojo"],
                           capture_output=True, text=True).stdout.split()
    newer = [(os.path.getmtime(os.path.join(ROOT, f)), f) for f in files
             if os.path.exists(os.path.join(ROOT, f)) and os.path.getmtime(os.path.join(ROOT, f)) > built]
    return max(newer)[1] if newer else ""


def check_build(allow_stale):
    """Stop when the extension is older than its sources, unless the caller accepts it. Returns the stale path."""
    stale = stale_extension()
    if stale and not allow_stale:
        raise SystemExit(f"build/qumo_py.so is older than {stale}: the benchmark would measure a previous build. "
                         "Run `make py` first (or pass --allow-stale; the report will say so).")
    return stale


def machine_meta(allow_stale):
    return {"loadavg_start": [round(x, 2) for x in os.getloadavg()], "other_cpu_pct_start": other_cpu_pct(),
            "extension_stale": check_build(allow_stale)}


def load_lines(meta, rows):
    """Markdown lines on how busy the machine was (empty for data recorded before this was measured)."""
    pcts = sorted(r["other_cpu_pct"] for r in rows if "other_cpu_pct" in r)
    if not pcts or "loadavg_start" not in meta:
        return ["Machine load was not recorded for this run."]
    med, top = pcts[len(pcts) // 2], pcts[-1]
    cores = meta.get("cpus") or 1
    limit = 100.0 * BUSY_SHARE * cores
    busy = sum(p > limit for p in pcts)
    out = [f"Machine load: other processes used a median of {med:.0f}% of one core between measurements (highest "
           f"{top:.0f}%; the machine has {cores} cores, 100% each); {busy} of {len(pcts)} measurements started with "
           f"more than {limit:.0f}%."]
    if med > limit or busy > len(pcts) // 4:
        out.append("**The machine was not idle.** Both SDKs use every core, so the times below are inflated and the "
                   "ratios between them are less reliable than on an idle machine.")
    if meta.get("extension_stale"):
        out.append(f"**Stale build**: `build/qumo_py.so` was older than `{meta['extension_stale']}` (run allowed "
                   "with --allow-stale); the QUMO numbers may not describe the commit above.")
    return out
