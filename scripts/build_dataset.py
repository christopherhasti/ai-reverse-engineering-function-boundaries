#!/usr/bin/env python3
"""
Step 1 of the pipeline: RAW DATA + DATA ANNOTATION (handbook Sec. 2.3.1-2.3.2).

Compiles open-source C programs with two compilers (gcc, clang) at four
optimization levels (O0-O3), producing x86-64 ELF binaries.  Ground-truth
function boundaries come "for free" from the (unstripped) symbol table, exactly
as the handbook describes: labels are taken from the source/compiler, and the
trained model is later applied to *stripped* binaries.

Usage:
    python scripts/build_dataset.py --src ../src --out data/bin [--jobs 2]

The source trees are cloned from GitHub (see README "Rebuilding the dataset").
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMPILERS = ["gcc", "clang"]
OPTS = ["O0", "O1", "O2", "O3"]
# -fcf-protection=none: Ubuntu's gcc inserts `endbr64` at every function entry by
# default (Intel CET).  That makes the task almost trivial, so the main
# experiments disable it; a separate CET-enabled test set is built for Exp. 5.
BASE_FLAGS = ["-w", "-fcf-protection=none", "-fno-asynchronous-unwind-tables"]


def split_of(name: str) -> str:
    """Deterministic program-level split (all 8 builds of one program share a split)."""
    fixed = {"lua": "train", "cjson": "train", "sds": "train",
             "kilo": "val",
             "parson": "train", "inih": "train",
             "zlib_minigzip": "test", "zlib_example": "test", "tinyaes": "test",
             "chibicc": "test", "lz4": "test"}
    if name in fixed:
        return fixed[name]
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 80 else "test")


def jobs_for(src: Path):
    """Return list of (program_name, [source files], extra_flags, libs)."""
    jobs = []
    algos = src / "TheAlgorithms_C"
    for c in sorted(algos.rglob("*.c")):
        try:
            txt = c.read_text(errors="ignore")
        except Exception:
            continue
        if "int main" not in txt and "void main" not in txt:
            continue
        rel = c.relative_to(algos).with_suffix("")
        name = "algo_" + "_".join(rel.parts)
        jobs.append((name, [c], [f"-I{c.parent}"], ["-lm"]))
    lua = src / "lua_lua"
    jobs.append(("lua", [lua / "onelua.c"], ["-DLUA_USE_LINUX", f"-I{lua}"], ["-lm", "-ldl"]))
    z = src / "madler_zlib"
    zsrc = [z / f"{n}.c" for n in "adler32 compress crc32 deflate gzclose gzlib gzread gzwrite "
            "infback inffast inflate inftrees trees uncompr zutil".split()]
    zfl = [f"-I{z}", "-DHAVE_UNISTD_H"]
    jobs.append(("zlib_minigzip", zsrc + [z / "test/minigzip.c"], zfl, []))
    jobs.append(("zlib_example", zsrc + [z / "test/example.c"], zfl, []))
    cj = src / "DaveGamble_cJSON"
    jobs.append(("cjson", [cj / "cJSON.c", cj / "test.c"], [f"-I{cj}"], ["-lm"]))
    jobs.append(("kilo", [src / "antirez_kilo/kilo.c"], [], []))
    aes = src / "kokke_tiny-AES-c"
    jobs.append(("tinyaes", [aes / "aes.c", aes / "test.c"], [f"-I{aes}", "-DAES128=1"], []))
    sds = src / "antirez_sds"
    jobs.append(("sds", [sds / "sds.c"], ["-DSDS_TEST_MAIN", f"-I{sds}"], []))
    chib = src / "rui314_chibicc"
    jobs.append(("chibicc", sorted(chib.glob("*.c")), ["-std=c11", "-D_GNU_SOURCE", f"-I{chib}"], []))
    lz = src / "lz4_lz4"
    jobs.append(("lz4", sorted((lz / "lib").glob("*.c")) + sorted((lz / "programs").glob("*.c")),
                 [f"-I{lz / 'lib'}", f"-I{lz / 'programs'}"], ["-lpthread"]))
    pa = src / "kgabis_parson"
    jobs.append(("parson", [pa / "parson.c", pa / "tests.c"], [f"-I{pa}"], ["-lm"]))
    ih = src / "benhoyt_inih"
    jobs.append(("inih", [ih / "ini.c", ih / "examples/ini_dump.c"], [f"-I{ih}"], []))
    return jobs


def compile_one(args):
    cc, opt, name, files, flags, libs, outdir, cet = args
    tag = f"{cc}_{opt}" + ("_cet" if cet else "")
    out = outdir / tag / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return tag, name, True
    fl = [f for f in BASE_FLAGS if not (cet and f.startswith("-fcf-protection"))]
    if cet:
        fl.append("-fcf-protection=full")
    cmd = [cc, f"-{opt}", *fl, *flags, *map(str, files), "-o", str(out), *libs]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    return tag, name, r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../src")
    ap.add_argument("--out", default="data/bin")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    src, outdir = Path(a.src), Path(a.out)
    progs = jobs_for(src)
    tasks = [(cc, opt, n, f, fl, l, outdir, False) for cc in COMPILERS for opt in OPTS for (n, f, fl, l) in progs]
    # CET-enabled variant of the test split only (Exp. 5)
    tasks += [("gcc", "O2", n, f, fl, l, outdir, True) for (n, f, fl, l) in progs if split_of(n) == "test"]
    ok = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (tag, name, good) in enumerate(ex.map(compile_one, tasks)):
            ok.setdefault(name, set())
            if good:
                ok[name].add(tag)
            if i % 200 == 0:
                print(f"[{i}/{len(tasks)}] compiled", flush=True)
    # keep only programs that built in all 8 main configurations (fair comparisons)
    full = {f"{c}_{o}" for c in COMPILERS for o in OPTS}
    manifest = [{"name": n, "split": split_of(n), "configs": sorted(t)}
                for n, t in ok.items() if full <= t]
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest)} programs built in all 8 configs "
          f"({sum(m['split']=='train' for m in manifest)} train / "
          f"{sum(m['split']=='val' for m in manifest)} val / "
          f"{sum(m['split']=='test' for m in manifest)} test)")


if __name__ == "__main__":
    sys.exit(main())
