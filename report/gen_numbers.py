#!/usr/bin/env python3
"""Writes report/numbers.tex: every result quoted in the report, read straight from
results/raw/*.json and results/tables/dataset_stats.json.  The report uses \\R{key}."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
V = {}


def put(k, v, fmt="{:.3f}"):
    V[k] = fmt.format(v) if isinstance(v, (float, np.floating)) else (f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))


def ms(vals, k):
    put(k, float(np.mean(vals)))
    put(k + "-sd", float(np.std(vals)))


# ---------------- dataset
st = json.loads((ROOT / "results/tables/dataset_stats.json").read_text())
CFG = [f"{c}_O{i}" for c in ("gcc", "clang") for i in range(4)]
for m in ("binaries", "functions", "bytes", "instructions"):
    put(f"ds-{m}", sum(st[c][m] for c in CFG))
put("ds-cet-binaries", st["gcc_O2_cet"]["binaries"])
put("ds-cet-functions", st["gcc_O2_cet"]["functions"])
man = json.loads((ROOT / "data/bin/manifest.json").read_text())
put("ds-programs", len(man))
for sp in ("train", "val", "test"):
    put(f"ds-prog-{sp}", sum(m["split"] == sp for m in man))
import pickle  # noqa: E402
fs = {"train": 0, "val": 0, "test": 0}
for c in CFG:
    for s in pickle.load(open(ROOT / f"data/processed/{c}.pkl", "rb")):
        fs[s["split"]] += len(s["starts"])
for sp, n in fs.items():
    put(f"ds-func-{sp}", n)
put("ds-start-rate", sum(st[c]["functions"] for c in CFG) / sum(st[c]["instructions"] for c in CFG) * 100, "{:.1f}")

# ---------------- E1
e1 = json.loads((RAW / "E1_main.json").read_text())["models"]
for k, d in e1.items():
    for met in ("precision", "recall", "f1"):
        ms([r["all"][met] for r in d["runs"]], f"e1-{k}-{met}")
    for c in CFG:
        ms([r[c]["f1"] for r in d["runs"]], f"e1-{k}-{c}")
put("e1-palmtree-thr", e1["palmtree"]["threshold"], "{:.2f}")
ea = json.loads((RAW / "E1_main.json").read_text())["error_analysis"]
for side, key in (("fn", "false_negatives"), ("fp", "false_positives")):
    for ctx, n in ea[key].items():
        put(f"ea-{side}-{ctx.replace(' + ', '-').replace(' ', '-')}", n)
    put(f"ea-{side}-total", sum(ea[key].values()))

# ---------------- E2
e2 = json.loads((RAW / "E2_cross_opt.json").read_text())
for k, mat in e2.items():
    for tr, row in mat.items():
        for te, v in row.items():
            put(f"e2-{k}-{tr[-2:]}-{te[-2:]}", v, "{:.2f}")
    off = [v for tr, row in mat.items() for te, v in row.items() if tr != te]
    put(f"e2-{k}-offdiag-mean", float(np.mean(off)), "{:.2f}")
    for grp, lv in (("opt", ("O2", "O3")), ("unopt", ("O0", "O1"))):
        v = [x for tr, row in mat.items() for te, x in row.items() if tr != te and tr[-2:] in lv]
        put(f"e2-{k}-from-{grp}", float(np.mean(v)), "{:.2f}")

# ---------------- E3
e3 = json.loads((RAW / "E3_cross_compiler.json").read_text())
for k, d in e3.items():
    for g, r in d.items():
        put(f"e3-{k}-{g.replace('->', '-')}", r["f1"])

# ---------------- E5
e5 = json.loads((RAW / "E5_cet.json").read_text())
for k, d in e5.items():
    for tag, r in d.items():
        for met in ("precision", "recall", "f1"):
            put(f"e5-{k}-{'cet' if 'cet' in tag else 'nocet'}-{met}", r[met])

# ---------------- E6
e6 = json.loads((RAW / "E6_speed.json").read_text())
put("e6-test-mb", e6["test_bytes"] / 1e6, "{:.1f}")
for k in ("heuristic", "palmtree", "opcode", "byte"):
    put(f"e6-{k}-sec", e6[f"{k}_sec"], "{:.1f}" if e6[f"{k}_sec"] < 10 else "{:.0f}")
for k in ("palmtree", "opcode", "byte"):
    put(f"e6-{k}-params", int(e6[f"{k}_params"]))

# ---------------- B-series (handbook model replication)
bp = RAW / "B_repo_replication.json"
if bp.exists():
    b = json.loads(bp.read_text())
    for k, n in b["n_windows"].items():
        put(f"b-n-{k}", n)
    put("b-unk-repo", 100 * b["unk_token_rate"]["repo"], "{:.1f}")
    put("b-unk-palmtree", 100 * b["unk_token_rate"]["palmtree"], "{:.1f}")
    for name in ("B1", "B2", "B3", "B2+B3"):
        if name not in b:
            continue
        key = name.replace("+", "")
        for part in ("val", "test_windows"):
            for met in ("precision", "recall", "f1", "accuracy"):
                ms([r[part][met] for r in b[name]], f"b-{key}-{part.replace('_', '')}-{met}")
    for name, d in b.get("B4", {}).items():
        key = name.replace("+", "")
        for met in ("precision", "recall", "f1", "tp", "fp", "fn"):
            v = d["all"][met]
            put(f"b4-{key}-{met}", v if isinstance(v, int) else float(v))
        for c in CFG:
            put(f"b4-{key}-{c}", float(d[c]["f1"]))
    others = [d["f1"] for n, dd in b.get("B4", {}).items() for c, d in dd.items()
              if n == "B1" and c not in ("all", "gcc_O0", "gcc_O1")]
    if others:
        put("b4-B1-others-max", max(others))

# share of test-set function starts directly preceded by alignment padding
for c in CFG:
    tot = pad = 0
    for smp in pickle.load(open(ROOT / f"data/processed/{c}.pkl", "rb")):
        if smp["split"] != "test":
            continue
        idx = {int(o): i for i, o in enumerate(smp["ins_off"])}
        for st0 in smp["starts"]:
            i = idx[int(st0)]
            if i == 0 or not smp["mask"][st0]:
                continue
            tot += 1
            pad += smp["ins_txt"][i - 1].startswith(("nop", "int3", "xchg ax ax"))
    put(f"pad-{c}", 100 * pad / tot, "{:.0f}")

with open(ROOT / "report/numbers.tex", "w") as f:
    f.write("% generated by gen_numbers.py -- do not edit by hand\n")
    for k, v in sorted(V.items()):
        f.write(f"\\expandafter\\def\\csname R:{k}\\endcsname{{{v}}}\n")
print(len(V), "values written")
