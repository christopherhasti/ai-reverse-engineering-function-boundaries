#!/usr/bin/env python3
"""
LIVE DEMO: find function boundaries in a *stripped* binary with deep learning.

  python demo.py demo/sample.c                    # compile (gcc -O2), strip, analyze
  python demo.py demo/sample.c --cc clang --opt O3
  python demo.py /path/to/some_elf_binary          # any x86-64 ELF (truth shown if it has symbols)
  python demo.py demo/sample.c --model all        # compare every approach side by side
  python demo.py demo/sample.c --listing          # annotated disassembly around each prediction
  python demo.py data/bin/gcc_O2/chibicc --model compare   # handbook's released model vs. ours
  python demo.py demo/sample_gcc_O2 --around sub          # padding before one function
  add --pause to any command to step through it one Enter at a time (presenting)
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import baselines as B  # noqa: E402
import data as D  # noqa: E402
import metrics as MT  # noqa: E402
from elfdata import disassemble, load_binary, strip_copy  # noqa: E402

if os.name == "nt":
    os.system("")          # turns on ANSI colour codes in Windows PowerShell / cmd consoles
C = dict(g="\033[32m", r="\033[31m", y="\033[33m", b="\033[1m", d="\033[2m", x="\033[0m")
NAMES = {"repo": "Handbook's released model (B1)",
         "palmtree": "PalmTree + BiLSTM", "opcode": "Opcode-embedding BiLSTM",
         "byte": "Byte-level Bi-RNN (Shin et al.)", "heuristic": "Heuristic (prologue/padding rules)"}


PAUSE = False


def step(n, msg):
    if PAUSE and n > 1:
        input(f"\n{C['d']}   (press Enter for step [{n}]){C['x']}")
    print(f"\n{C['b']}[{n}] {msg}{C['x']}")


def predict(kind, sample, stripped_bin):
    """Returns (positions, probabilities, threshold) for one approach."""
    if kind == "heuristic":
        return sample["ins_off"], B.heuristic_probs(sample["ins_txt"]), 0.5
    if kind == "repo":
        # the handbook repository's own model, run exactly as released (see repo_replication.py):
        # repo token format, 20-instruction windows, scanned over the whole binary (experiment B4)
        import torch
        import repo_replication as R
        ck = torch.load(ROOT / "checkpoints/repo_b1.pt", map_location="cpu", weights_only=False)
        model = R.RepoNN(aligned=ck["aligned"])
        model.load_state_dict(ck["state_dict"])
        txt = [R.repo_fmt(*(r.split(" ", 1) + [""])[:2]) for r in sample["ins_raw"]]
        cache = R.UnmaskedCache(ROOT / "data/demo_repofmt_cache.npz")
        E = cache.lookup(txt)
        cache.save()
        torch.manual_seed(0)
        return sample["ins_off"], R.scan_binary(model, E), 0.5
    import train as T
    model, info = T.load(ROOT / f"checkpoints/{kind}.pt")
    item = D.make_items([sample], kind, cache=T.get_cache() if kind == "palmtree" else None,
                        opvocab=info["opvocab"])[0]
    return item["POS"], D.predict_item(model, item), info["threshold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="C source file or x86-64 ELF binary")
    ap.add_argument("--cc", default="gcc")
    ap.add_argument("--opt", default="O2")
    ap.add_argument("--model", default="palmtree", choices=["palmtree", "opcode", "byte", "heuristic", "repo", "compare", "all"],
                    help="compare = handbook's released model vs. our PalmTree tagger")
    ap.add_argument("--listing", action="store_true", help="print annotated disassembly")
    ap.add_argument("--around", metavar="NAME", help="listing for one function only (implies --listing)")
    ap.add_argument("--pause", action="store_true", help="wait for Enter before each step (presenting)")
    ap.add_argument("--all-rows", action="store_true", help="print every row of step [5] on large programs")
    a = ap.parse_args()
    global PAUSE
    PAUSE = a.pause
    tmp = Path(tempfile.mkdtemp())
    target = Path(a.target)

    if target.suffix == ".c":
        step(1, f"Compile {target.name} with {a.cc} -{a.opt}")
        binary = tmp / target.stem
        cmd = [a.cc, f"-{a.opt}", "-fcf-protection=none", "-fno-asynchronous-unwind-tables", "-w",
               str(target), "-o", str(binary)]
        print("   $", " ".join(cmd))
        subprocess.run(cmd, check=True)
    else:
        step(1, f"Use existing binary {target}")
        binary = target

    step(2, "Strip the binary (this is what an analyst actually receives)")
    try:
        stripped = strip_copy(binary, tmp / (binary.name + ".stripped"))
        nm = subprocess.run(["nm", str(stripped)], capture_output=True, text=True)
        print(f"   $ nm {stripped.name}  ->  {(nm.stderr or nm.stdout).strip()}")
    except (OSError, subprocess.CalledProcessError):
        # no GNU strip here (Windows, or macOS on a Linux binary): the model never reads
        # symbols anyway (load_binary(use_symbols=False) below), so analyze a plain copy
        stripped = tmp / (binary.name + ".stripped")
        shutil.copy(binary, stripped)
        print("   (GNU strip not available here; symbols are ignored by the model instead)")
    truth = load_binary(binary)                        # labels from the unstripped original
    has_truth = len(truth.starts) > 0
    b = load_binary(stripped, use_symbols=False)       # the model only ever sees this
    b.mask = truth.mask if has_truth else b.mask
    print(f"   .text section: {len(b.text):,} bytes at 0x{b.vaddr:x}")

    step(3, "Disassemble (capstone, linear sweep) and normalize for PalmTree")
    d = disassemble(b)
    print(f"   {len(d.offsets):,} instructions, {len(set(d.text)):,} unique after normalization")
    # show a few instructions whose rewrite actually changes something (ptr, decimal, addresses)
    shown = [(r, n) for r, n in zip(d.raw, d.text)
             if n != r.replace(",", "") and ("ptr" in r or "rip" in r or "0x" in r)]
    for raw, norm in shown[:4]:
        print(f"   {C['d']}{raw:<38}{C['x']} -> {norm}")
    sample = dict(name=binary.name, text=b.text, starts=truth.starts, mask=b.mask,
                  ins_off=d.offsets, ins_txt=d.text, ins_raw=d.raw, config="demo")

    kinds = {"all": ["heuristic", "repo", "byte", "opcode", "palmtree"],
             "compare": ["repo", "palmtree"]}.get(a.model, [a.model])
    step(4, "Predict function starts: " + ", ".join(NAMES[k] for k in kinds))
    preds = {}
    for k in kinds:
        t = time.time()
        pos, p, thr = predict(k, sample, stripped)
        preds[k] = (pos, p, thr)
        print(f"   {NAMES[k]:<36} {int(((p >= thr) & b.mask[pos]).sum()):4d} starts predicted  ({time.time() - t:.2f}s)")

    main_k = kinds[-1]
    pos, p, thr = preds[main_k]
    true_set = set(truth.starts.tolist())
    ins_index = {int(o): i for i, o in enumerate(d.offsets)}
    step(5, f"Recovered functions ({NAMES[main_k]})")
    print(f"   {'address':>10}  {'P(start)':>8}  {'verdict':<9} {'true name':<26} first instructions")
    pred_set = {int(o) for o, q in zip(pos, p) if q >= thr and b.mask[o]}
    rows = sorted(pred_set | (true_set if has_truth else set()))
    if len(rows) > 25 and not a.all_rows:     # large program: show a sample, keep the screen readable
        print(f"   {C['d']}(showing the first 12 of {len(rows)} rows; --all-rows prints every one){C['x']}")
        rows = rows[:12]
    for off in rows:
        q = float(p[np.searchsorted(pos, off)]) if off in set(pos.tolist()) else 0.0
        if has_truth:
            v = ("TP", C["g"]) if off in pred_set and off in true_set else \
                (("FP", C["r"]) if off in pred_set else ("MISSED", C["y"]))
        else:
            v = ("?", "")
        i = ins_index.get(off)
        first = " ; ".join(d.raw[i:i + 3]) if i is not None else "(mid-instruction)"
        name = truth.func_names.get(off, "-") if has_truth else ""
        print(f"   0x{b.vaddr + off:08x}  {q:8.3f}  {v[1]}{v[0]:<9}{C['x']} {name:<26} {first[:60]}")

    if has_truth:
        step(6, "Score against ground truth from the unstripped symbol table")
        print(f"   {'approach':<36} {'P':>6} {'R':>6} {'F1':>6}   TP  FP  FN")
        plain = []
        for k in kinds:
            ps, pr, th = preds[k]
            it = dict(Y=np.isin(ps, truth.starts).astype(int), M=b.mask[ps])
            r = MT.score([it], [pr], th)
            print(f"   {NAMES[k]:<36} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f}  "
                  f"{r['tp']:3d} {r['fp']:3d} {r['fn']:3d}")
            plain.append(f"   {NAMES[k]}: found {r['tp']} of {r['tp'] + r['fn']} functions, "
                         f"{r['fp']} false alarm{'s' if r['fp'] != 1 else ''}")
        print(f"\n{C['b']}   In plain words:{C['x']}")
        for line in plain:
            print(C["b"] + line + C["x"])

    if a.listing or a.around:
        step(7, "Annotated disassembly around each predicted / true start"
             + (f" (function {a.around} only)" if a.around else ""))
        show = sorted(pred_set | true_set)
        if a.around:
            show = [o for o in show if truth.func_names.get(o) == a.around]
            if not show:
                print(f"   no function named {a.around!r} in this binary")
        for off in show:
            i = ins_index.get(off)
            if i is None:
                continue
            print("   " + "-" * 70)
            for j in range(max(0, i - 3), min(len(d.raw), i + 3)):
                o = int(d.offsets[j])
                mark = ">>" if j == i else "  "
                tag = (" <- TRUE start " + truth.func_names.get(o, "")) if o in true_set else \
                      (" <- padding" if d.raw[j].startswith(("nop", "int3")) else "")
                pj = float(p[np.searchsorted(pos, o)]) if main_k != "byte" else float(p[o])
                print(f"   {mark} 0x{b.vaddr + o:08x}  p={pj:5.3f}  {d.raw[j]:<40}{tag}")


if __name__ == "__main__":
    main()
