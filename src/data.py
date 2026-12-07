"""
Turns processed binaries into model-ready sequences, plus windowing utilities.

Every sequence item is a dict with
  X   : model input per position (bytes / opcode ids / PalmTree vectors)
  Y   : 1 if a function starts at this position, else 0
  M   : True if this position is scored (False inside CRT stubs / padding of windows)
  POS : byte offset of the position inside .text (lets us compare byte- and
        instruction-level models on the same footing)
"""
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
ALL_TAGS = [f"{c}_{o}" for c in ("gcc", "clang") for o in ("O0", "O1", "O2", "O3")]


def load_samples(tags, split=None):
    out = []
    for t in tags:
        with open(PROC / f"{t}.pkl", "rb") as f:
            for s in pickle.load(f):
                if split is None or s["split"] == split:
                    s["config"] = t
                    out.append(s)
    return out


# ----------------------------------------------------------- opcode features
_REG = re.compile(r"^([re]?[a-d]x|[re]?[sd]il?|[re]?[sb]pl?|r\d+[dwb]?|[a-d][lh]|[xyz]mm\d+|[c-gs]s|rip)$")


def operand_pattern(txt):
    """'mov qword [ rbp - 0x8 ] rax' -> 'mem,reg'  (coarse operand kinds)."""
    toks = txt.split()[1:]
    kinds, depth = [], 0
    for t in toks:
        if t == "[":
            depth += 1
            if not kinds or kinds[-1] != "mem":
                kinds.append("mem")
        elif t == "]":
            depth -= 1
        elif depth:
            continue
        elif t in ("byte", "word", "dword", "qword", "xmmword", "tbyte", "ymmword"):
            continue
        elif t == "address":
            kinds.append("addr")
        elif t.startswith("0x") or t.startswith("-0x"):
            kinds.append("imm")
        elif _REG.match(t):
            kinds.append("reg")
        else:
            kinds.append("other")
    return ",".join(kinds) or "none"


class OpcodeVocab:
    def __init__(self, samples, min_count=2):
        mc, oc = Counter(), Counter()
        for s in samples:
            for t in s["ins_txt"]:
                mc[t.split()[0]] += 1
                oc[operand_pattern(t)] += 1
        self.mnem = {"<unk>": 0, **{m: i + 1 for i, m in enumerate(k for k, v in mc.items() if v >= min_count)}}
        self.ops = {"<unk>": 0, **{m: i + 1 for i, m in enumerate(k for k, v in oc.items() if v >= min_count)}}

    def encode(self, texts):
        return np.array([[self.mnem.get(t.split()[0], 0), self.ops.get(operand_pattern(t), 0)] for t in texts],
                        dtype=np.int64).reshape(-1, 2)


# ----------------------------------------------------------- sequence items
def make_items(samples, kind, cache=None, opvocab=None):
    items = []
    for s in samples:
        if kind == "byte":
            X = s["text"].astype(np.int64)
            pos = np.arange(len(X))
        else:
            pos = s["ins_off"]
            X = cache.lookup(s["ins_txt"]) if kind == "palmtree" else opvocab.encode(s["ins_txt"])
        Y = np.isin(pos, s["starts"]).astype(np.int64)
        M = s["mask"][pos]
        items.append(dict(X=X, Y=Y, M=M, POS=pos, name=s["name"], config=s.get("config", "")))
    return items


def train_windows(items, L, rng):
    """Cut every sequence into windows of length L with a random phase (data augmentation)."""
    wins = []
    for it in items:
        n = len(it["Y"])
        start = -int(rng.integers(0, L))
        for a in range(start, n, L):
            lo, hi = max(a, 0), min(a + L, n)
            if hi - lo < 8 or not it["M"][lo:hi].any():
                continue
            wins.append((it, lo, hi))
    rng.shuffle(wins)
    return wins


def collate(wins, L):
    it0 = wins[0][0]
    xs = it0["X"]
    shape = (len(wins), L) + xs.shape[1:]
    X = np.zeros(shape, dtype=xs.dtype)
    Y = np.zeros((len(wins), L), dtype=np.int64)
    M = np.zeros((len(wins), L), dtype=bool)
    for i, (it, lo, hi) in enumerate(wins):
        X[i, : hi - lo] = it["X"][lo:hi]
        Y[i, : hi - lo] = it["Y"][lo:hi]
        M[i, : hi - lo] = it["M"][lo:hi]
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


@torch.no_grad()
def predict_item(model, item, L=512, ctx=64, batch=64):
    """Sliding-window inference with `ctx` positions of context on each side;
    returns P(start) for every position of the sequence."""
    model.eval()
    X = item["X"]
    n = len(X)
    probs = np.zeros(n, dtype=np.float32)
    core = L - 2 * ctx
    spans = [(c, min(c + core, n)) for c in range(0, n, core)]
    for b in range(0, len(spans), batch):
        chunk = spans[b: b + batch]
        xs = np.zeros((len(chunk), L) + X.shape[1:], dtype=X.dtype)
        meta = []
        for i, (c0, c1) in enumerate(chunk):
            lo, hi = max(c0 - ctx, 0), min(c1 + ctx, n)
            xs[i, : hi - lo] = X[lo:hi]
            meta.append((c0, c1, lo))
        logits = model(torch.from_numpy(xs))
        p = torch.softmax(logits, -1)[..., 1].numpy()
        for i, (c0, c1, lo) in enumerate(meta):
            probs[c0:c1] = p[i, c0 - lo: c1 - lo]
    return probs
