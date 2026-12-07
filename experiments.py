#!/usr/bin/env python3
"""
Runs every experiment in the report and writes results/raw/<exp>.json.

  E1  main comparison: 5 approaches x 8 compiler/optimization configs
  E2  generalization across optimization levels (train on one gcc -Ox, test on all)
  E3  generalization across compilers (train gcc -> test clang, and reverse)
  E4  the handbook repo's sampling scheme vs. realistic whole-binary evaluation
  E5  effect of Intel CET (endbr64) on every approach
  E6  error analysis + inference speed

Usage:  python experiments.py            (all, ~45 min on a 2-core laptop CPU)
        python experiments.py E1 E4      (subset)
Then:   python make_figures.py
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import baselines as B  # noqa: E402
import data as D  # noqa: E402
import metrics as MT  # noqa: E402
from models import build  # noqa: E402
from train import evaluate, get_cache, save, train_model  # noqa: E402

RAW = ROOT / "results/raw"
RAW.mkdir(parents=True, exist_ok=True)
GCC = [f"gcc_O{i}" for i in range(4)]
CLANG = [f"clang_O{i}" for i in range(4)]
SEEDS = [0, 1, 2]
BYTE_EPOCHS = 8


def dump(name, obj):
    (RAW / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(f"==> wrote results/raw/{name}.json", flush=True)


def slim(res):
    return {k: {m: round(v, 4) if isinstance(v, float) else v for m, v in r.items()} for k, r in res.items()}


# --------------------------------------------------------------------- E1
def E1():
    out = {"models": {}}
    te = D.load_samples(D.ALL_TAGS, "test")
    tr = D.load_samples(D.ALL_TAGS, "train")
    t = time.time()
    it, p = B.run_heuristic(te)
    out["models"]["heuristic"] = dict(runs=[slim(MT.score_by_config(it, p, 0.5))], sec=time.time() - t)
    t = time.time()
    g = B.GBTBaseline(tr)
    it, p = g.predict(te)
    out["models"]["gbt"] = dict(runs=[slim(MT.score_by_config(it, p, 0.5))], sec=time.time() - t,
                                pr=MT.pr_curve(it, p))
    for kind, seeds in (("palmtree", SEEDS), ("opcode", SEEDS), ("byte", [0])):
        runs, hists = [], []
        for sd in seeds:
            t = time.time()
            model, info = train_model(kind, D.ALL_TAGS, seed=sd, epochs=BYTE_EPOCHS if kind == "byte" else None,
                                      log_prefix=f"E1 seed{sd} ")
            items, probs, res = evaluate(model, info, D.ALL_TAGS)
            runs.append(slim(res))
            hists.append(info["history"])
            if sd == 0:
                save(model, info, ROOT / f"checkpoints/{kind}.pt")
                pr = MT.pr_curve(items, probs)
                if kind == "palmtree":
                    out["error_analysis"] = error_analysis(items, probs, info["threshold"], te)
            print(f"E1 {kind} seed{sd}: F1 {res['all']['f1']:.4f}  ({time.time() - t:.0f}s)", flush=True)
        out["models"][kind] = dict(runs=runs, history=hists, pr=pr, threshold=info["threshold"])
    dump("E1_main", out)


def error_analysis(items, probs, thr, samples):
    """Classify false negatives / positives by what precedes the instruction."""
    by = {(s["config"], s["name"]): s for s in samples}
    fn_ctx, fp_ctx = Counter(), Counter()
    examples = []
    for it, p in zip(items, probs):
        s = by[(it["config"], it["name"])]
        txt = s["ins_txt"]
        for i in np.where(it["M"])[0]:
            pred, y = p[i] >= thr, it["Y"][i] == 1
            if pred == y:
                continue
            j, padded = i - 1, False
            while j >= 0 and txt[j].startswith(B.PAD):
                j, padded = j - 1, True
            prev = txt[j].split()[0] if j >= 0 else "<begin>"
            prev = prev if prev in ("ret", "jmp", "call", "ud2") else ("jcc" if prev.startswith("j") else "other")
            key = f"after {prev}" + (" + padding" if padded else "")
            (fn_ctx if y else fp_ctx)[key] += 1
            if len(examples) < 30:
                examples.append(dict(kind="FN" if y else "FP", config=it["config"], binary=it["name"],
                                     context=txt[max(0, i - 3): i], insn=txt[i], next=txt[i + 1: i + 3],
                                     prob=float(p[i])))
    return dict(false_negatives=dict(fn_ctx), false_positives=dict(fp_ctx), examples=examples)


# --------------------------------------------------------------------- E2
def E2():
    out = {}
    for kind in ("palmtree", "opcode", "byte"):
        mat = {}
        for trc in GCC:
            model, info = train_model(kind, [trc], epochs=6 if kind == "byte" else None, verbose=False)
            _, _, res = evaluate(model, info, GCC)
            mat[trc] = {k: round(v["f1"], 4) for k, v in res.items() if k != "all"}
            print(f"E2 {kind} train {trc}: {mat[trc]}", flush=True)
        out[kind] = mat
    dump("E2_cross_opt", out)


# --------------------------------------------------------------------- E3
def E3():
    out = {}
    for kind in ("palmtree", "opcode", "byte"):
        out[kind] = {}
        for src, dst, src_tags, dst_tags in (("gcc", "clang", GCC, CLANG), ("clang", "gcc", CLANG, GCC)):
            model, info = train_model(kind, src_tags, epochs=5 if kind == "byte" else None, verbose=False)
            for name, tags in ((f"{src}->{src}", src_tags), (f"{src}->{dst}", dst_tags)):
                _, _, res = evaluate(model, info, tags)
                out[kind][name] = slim({"all": res["all"]})["all"]
                print(f"E3 {kind} {name}: F1 {res['all']['f1']:.4f}", flush=True)
    dump("E3_cross_compiler", out)


# --------------------------------------------------------------------- E4
def repo_style_samples(samples, rng, n_ins=20):
    """Re-implementation of the handbook repo's datapreprocess.py: for every function,
    window = last k instructions of the function + first (20-k) instructions of the
    SAME function, k ~ U[5,15]; exactly one positive label at position k."""
    X, Y = [], []
    for s in samples:
        off, txt = s["ins_off"], s["ins_txt"]
        idx = np.searchsorted(off, s["starts"])
        bounds = list(idx) + [len(off)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            body = [t for t in txt[a:b]]
            while body and body[-1].startswith(B.PAD):
                body.pop()
            if len(body) < 20:
                continue
            k = int(rng.integers(5, 16))
            seq = body[len(body) - k:] + body[: n_ins - k]
            y = np.zeros(n_ins, np.int64)
            y[k] = 1
            X.append(seq)
            Y.append(y)
    return X, np.array(Y)


def E4():
    rng = np.random.default_rng(0)
    cache = get_cache()
    tr = D.load_samples(D.ALL_TAGS, "train")
    te = D.load_samples(D.ALL_TAGS, "test")
    Xtr, Ytr = repo_style_samples(tr, rng)
    Xte, Yte = repo_style_samples(te, rng)
    emb = lambda X: np.stack([cache.lookup(x) for x in X]).astype(np.float32)  # noqa: E731
    Etr, Ete = emb(Xtr), emb(Xte)
    print(f"E4 repo-style samples: train {len(Xtr)}, test {len(Xte)}", flush=True)
    torch.manual_seed(0)
    model = build("palmtree")
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for ep in range(10):
        model.train()
        perm = rng.permutation(len(Etr))
        for b in range(0, len(perm), 64):
            i = perm[b: b + 64]
            logits = model(torch.from_numpy(Etr[i]))
            loss = F.cross_entropy(logits.reshape(-1, 2), torch.from_numpy(Ytr[i]).reshape(-1),
                                   weight=torch.tensor([1.0, 5.0]))
            opt.zero_grad(); loss.backward(); opt.step()

    def window_eval(m):
        m.eval()
        with torch.no_grad():
            p = torch.softmax(m(torch.from_numpy(Ete)), -1)[..., 1].numpy()
        pred = p >= 0.5
        tp = int((pred & (Yte == 1)).sum()); fp = int((pred & (Yte == 0)).sum()); fn = int((~pred & (Yte == 1)).sum())
        acc_pos = float((p.argmax(1) == Yte.argmax(1)).mean())
        return dict(**MT.prf(tp, fp, fn), top1_position_accuracy=acc_pos)

    info = dict(kind="palmtree", opvocab=None, threshold=0.5)
    out = {"n_train_windows": len(Xtr), "n_test_windows": len(Xte)}
    out["repo_model_on_repo_windows"] = window_eval(model)
    _, _, res = evaluate(model, info, D.ALL_TAGS)
    out["repo_model_on_real_binaries"] = slim(res)
    real_model, real_info = __import__("train").load(ROOT / "checkpoints/palmtree.pt")
    out["real_model_on_repo_windows"] = window_eval(real_model)
    _, _, res2 = evaluate(real_model, real_info, D.ALL_TAGS)
    out["real_model_on_real_binaries"] = slim(res2)
    for k in ("repo_model_on_repo_windows", "repo_model_on_real_binaries", "real_model_on_repo_windows",
              "real_model_on_real_binaries"):
        v = out[k]["all"] if "all" in out[k] else out[k]
        print(f"E4 {k}: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}", flush=True)
    dump("E4_repo_sampling", out)


# --------------------------------------------------------------------- E5
def E5():
    import train as T
    out = {}
    gbt = B.GBTBaseline(D.load_samples(D.ALL_TAGS, "train"))
    for tag in ("gcc_O2", "gcc_O2_cet"):
        te = D.load_samples([tag], "test")
        it, p = B.run_heuristic(te)
        out.setdefault("heuristic", {})[tag] = slim({"a": MT.score(it, p, 0.5)})["a"]
        items = B._items(te)
        p = [B.heuristic_probs(i["txt"], cet=False) for i in items]
        out.setdefault("heuristic_no_endbr_rule", {})[tag] = slim({"a": MT.score(items, p, 0.5)})["a"]
        it, p = gbt.predict(te)
        out.setdefault("gbt", {})[tag] = slim({"a": MT.score(it, p, 0.5)})["a"]
        for kind in ("palmtree", "opcode", "byte"):
            model, info = T.load(ROOT / f"checkpoints/{kind}.pt")
            _, _, res = evaluate(model, info, [tag], samples=te)
            out.setdefault(kind, {})[tag] = slim({"a": res["all"]})["a"]
    for k, v in out.items():
        print(f"E5 {k}: " + "  ".join(f"{t} F1 {r['f1']:.3f}" for t, r in v.items()), flush=True)
    dump("E5_cet", out)


# --------------------------------------------------------------------- E6
def E6():
    """Inference throughput on the test split (CPU)."""
    import train as T
    te = D.load_samples(D.ALL_TAGS, "test")
    nbytes = sum(len(s["text"]) for s in te)
    out = {"test_bytes": nbytes}
    t = time.time(); B.run_heuristic(te); out["heuristic_sec"] = time.time() - t
    for kind in ("palmtree", "opcode", "byte"):
        model, info = T.load(ROOT / f"checkpoints/{kind}.pt")
        t = time.time()
        evaluate(model, info, D.ALL_TAGS, samples=te)
        out[f"{kind}_sec"] = time.time() - t
        out[f"{kind}_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out["palmtree_transformer_params"] = 3228416
    print("E6", out, flush=True)
    dump("E6_speed", out)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["E1", "E2", "E3", "E4", "E5", "E6"]
    for e in todo:
        t = time.time()
        print(f"\n######## {e} ########", flush=True)
        globals()[e]()
        print(f"######## {e} done in {time.time() - t:.0f}s", flush=True)
