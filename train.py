#!/usr/bin/env python3
"""
Train + evaluate a function-boundary model.

Examples
  python train.py --model palmtree                       # all 8 configs, default hparams
  python train.py --model byte --epochs 6
  python train.py --model palmtree --train gcc_O0 --test gcc_O0 gcc_O1 gcc_O2 gcc_O3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import data as D  # noqa: E402
import metrics as MT  # noqa: E402
from models import build  # noqa: E402

torch.set_num_threads(max(1, torch.get_num_threads()))

DEFAULTS = {
    #          window  batch  lr     epochs
    "byte":     dict(L=256, batch=64, lr=3e-3, epochs=8),
    "opcode":   dict(L=128, batch=32, lr=2e-3, epochs=10),
    "palmtree": dict(L=128, batch=32, lr=2e-3, epochs=10),
}
_CACHE = None


def get_cache():
    global _CACHE
    if _CACHE is None:
        from palmtree_embed import EmbeddingCache
        _CACHE = EmbeddingCache()
    return _CACHE


def prepare(kind, samples, opvocab=None):
    return D.make_items(samples, kind, cache=get_cache() if kind == "palmtree" else None, opvocab=opvocab)


def train_model(kind, train_tags, epochs=None, pos_weight=5.0, seed=0, verbose=True,
                train_samples=None, val_samples=None, log_prefix=""):
    hp = dict(DEFAULTS[kind])
    if epochs:
        hp["epochs"] = epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = train_samples if train_samples is not None else D.load_samples(train_tags, "train")
    va = val_samples if val_samples is not None else D.load_samples(train_tags, "val")
    opvocab = D.OpcodeVocab(tr) if kind == "opcode" else None
    kw = dict(n_mnem=len(opvocab.mnem), n_ops=len(opvocab.ops)) if kind == "opcode" else {}
    model = build(kind, **kw)
    tr_items, va_items = prepare(kind, tr, opvocab), prepare(kind, va, opvocab)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, hp["epochs"])
    w = torch.tensor([1.0, pos_weight])           # weighted loss for class imbalance (handbook Sec. 2.5)
    hist = []
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        wins = D.train_windows(tr_items, hp["L"], rng)
        for b in range(0, len(wins), hp["batch"]):
            X, Y, M = D.collate(wins[b: b + hp["batch"]], hp["L"])
            logits = model(X)
            loss = F.cross_entropy(logits[M], Y[M], weight=w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        vp = [D.predict_item(model, it) for it in va_items]
        vs = MT.score(va_items, vp, 0.5)
        hist.append(dict(epoch=ep, train_loss=tot / max(nb, 1), val_f1=vs["f1"],
                         val_precision=vs["precision"], val_recall=vs["recall"], sec=time.time() - t0))
        if verbose:
            print(f"{log_prefix}[{kind}] epoch {ep:2d} loss {tot / max(nb, 1):.4f}  "
                  f"val P {vs['precision']:.3f} R {vs['recall']:.3f} F1 {vs['f1']:.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    vp = [D.predict_item(model, it) for it in va_items]
    thr = MT.best_threshold(va_items, vp)
    return model, dict(kind=kind, opvocab=opvocab, threshold=thr, hparams=hp, train_tags=train_tags,
                       history=hist)


def evaluate(model, info, test_tags, split="test", samples=None):
    kind = info["kind"]
    te = samples if samples is not None else D.load_samples(test_tags, split)
    items = prepare(kind, te, info["opvocab"])
    probs = [D.predict_item(model, it) for it in items]
    return items, probs, MT.score_by_config(items, probs, info["threshold"])


def save(model, info, path):
    torch.save(dict(state_dict=model.state_dict(), **{k: v for k, v in info.items()}), path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    kw = dict(n_mnem=len(ck["opvocab"].mnem), n_ops=len(ck["opvocab"].ops)) if ck["kind"] == "opcode" else {}
    model = build(ck["kind"], **kw)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(DEFAULTS), default="palmtree")
    ap.add_argument("--train", nargs="+", default=D.ALL_TAGS)
    ap.add_argument("--test", nargs="+", default=D.ALL_TAGS)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, info = train_model(a.model, a.train, a.epochs)
    _, _, res = evaluate(model, info, a.test)
    print(json.dumps({k: {m: round(v, 4) for m, v in r.items()} for k, r in res.items()}, indent=1))
    out = Path(a.out or ROOT / f"checkpoints/{a.model}.pt")
    save(model, info, out)
    print("saved", out)


if __name__ == "__main__":
    main()
