#!/usr/bin/env python3
"""
Step 2: turn compiled binaries into training samples.

For every binary we store
  * byte level : .text bytes, per-byte start label, per-byte mask
  * insn level : linear-sweep instruction offsets + PalmTree-normalized strings
Output: data/processed/<compiler>_<opt>.pkl  (one list of samples per config)
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elfdata import disassemble, load_binary  # noqa: E402


def main():
    bindir = ROOT / "data/bin"
    outdir = ROOT / "data/processed"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bindir / "manifest.json").read_text())
    tags = sorted({t for m in manifest for t in m["configs"]})
    stats = {}
    for tag in tags:
        samples, aligned, total = [], 0, 0
        for m in manifest:
            if tag not in m["configs"]:
                continue
            b = load_binary(bindir / tag / m["name"], name=m["name"])
            d = disassemble(b)
            insn_set = set(d.offsets.tolist())
            aligned += sum(int(s) in insn_set for s in b.starts)
            total += len(b.starts)
            samples.append(dict(name=m["name"], split=m["split"], text=b.text, starts=b.starts,
                                mask=b.mask, func_names=b.func_names,
                                ins_off=d.offsets, ins_txt=d.text))
        with open(outdir / f"{tag}.pkl", "wb") as f:
            pickle.dump(samples, f)
        nbytes = sum(len(s["text"]) for s in samples)
        stats[tag] = dict(binaries=len(samples), functions=total, bytes=int(nbytes),
                          instructions=int(sum(len(s["ins_off"]) for s in samples)),
                          starts_on_insn_boundary=round(aligned / max(total, 1), 5))
        print(tag, stats[tag], flush=True)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/dataset_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
