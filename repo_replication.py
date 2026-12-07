#!/usr/bin/env python3
"""
Replication of the HANDBOOK REPOSITORY'S OWN boundary model (experiments B1-B4).

Unlike train.py (our redesigned tagger), this script keeps the released code's
choices so their effect can be measured one at a time:

  * samples  - datapreprocess.py: for each function draw k ~ U[5,15]; window =
               last k instructions of the function + first 20-k instructions of
               the SAME function; one label at position k.  Kept only if the two
               parts total 20 instructions.  At most 10,000 samples, shuffled,
               10% held out for validation (json_iterator.py).
  * tokens   - binary_structure.get_disas(): capstone `mnemonic op_str` with commas
               removed and spaces around [ ] : *  (keeps `ptr`, decimal constants,
               full addresses).
  * PalmTree - mean over ALL 20 token positions, padding included (eval_utils.encode).
  * model    - train.py class NN: forward and backward LSTMCells (128), a second
               LSTMCell (256) over [forward_i ; backward_pi(i)], Linear(256, 2);
               hidden states re-drawn with Kaiming-normal noise on every forward.
               In the released code backward states are never re-ordered, so
               pi(i) = 19 - i  ("alignment bug").
  * training - CrossEntropy averaged over the 20 positions, summed over a batch
               of 500 samples; Adam lr 1e-2; ReduceLROnPlateau(patience 10,
               min_lr 1e-6) on validation loss; 49 epochs.

Deviations (needed to run, do not change the model): x86-64 instead of x86-32
(PalmTree's vocabulary is 64-bit: rax, r8-r15, qword), PalmTree in eval mode
(the pickled model is in training mode, so dropout made every embedding random),
embeddings cached, the per-sample Python loop vectorized over the batch
(mathematically identical; Kaiming init of a (B,128) tensor has the same std as
of a (1,128) tensor because fan_in = 128 in both).

Experiments
  B1  released configuration
  B2  B1 + backward states re-aligned (pi(i) = i)
  B3  B1 + instructions rewritten into PalmTree's token format
  B4  best of B1-B3 applied to whole unseen binaries: 20-instruction windows
      every 10 instructions, each instruction judged by the window in which it
      sits at positions 5-14 (positions 0-4 / 15-19 of the first / last window
      cover the edges).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import data as D  # noqa: E402
import metrics as MT  # noqa: E402
from elfdata import _md, load_binary, normalize  # noqa: E402
from palmtree_embed import PalmTree  # noqa: E402

torch.set_num_threads(max(1, torch.get_num_threads()))
OUT = ROOT / "results/raw/B_repo_replication.json"
CACHE = {"repo": ROOT / "data/palmtree_cache_repofmt_unmasked.npz",
         "palmtree": ROOT / "data/palmtree_cache_ptfmt_unmasked.npz"}
SEEDS = [0, 1, 2]


# ------------------------------------------------------------ disassembly
def repo_fmt(mn, op):
    """binary_structure.get_disas(), verbatim string handling."""
    return mn + " " + op.replace(",", "").replace("[", "[ ").replace("]", " ]").replace(":", " : ").replace("*", " * ")


def load_functions(tags, split):
    """Per binary: instruction lists (both formats), offsets, function ranges, mask."""
    manifest = json.loads((ROOT / "data/bin/manifest.json").read_text())
    out = []
    for tag in tags:
        for m in manifest:
            if m["split"] != split or tag not in m["configs"]:
                continue
            b = load_binary(ROOT / "data/bin" / tag / m["name"], name=m["name"])
            offs, rf, pf = [], [], []
            for (addr, size, mn, op) in _md.disasm_lite(b.text.tobytes(), b.vaddr):
                offs.append(addr - b.vaddr)
                rf.append(repo_fmt(mn, op))
                pf.append(normalize(mn, op))
            offs = np.array(offs)
            funcs = []
            for s in b.starts:
                e = s + b.func_sizes[int(s)]
                i0, i1 = np.searchsorted(offs, s), np.searchsorted(offs, e)
                funcs.append((i0, i1))
            out.append(dict(name=m["name"], config=tag, offs=offs, repo=rf, palmtree=pf,
                            funcs=funcs, starts=b.starts, mask=b.mask[offs]))
    return out


def repo_windows(bins, rng):
    """datapreprocess.py task_bb(): end of function + start of the same function."""
    S = []
    for b in bins:
        for (i0, i1) in b["funcs"]:
            k = int(rng.integers(5, 16))
            n = i1 - i0
            begin = list(range(i0, i0 + min(20 - k, n)))
            end = list(range(max(i1 - k, i0), i1))
            if len(begin) + len(end) == 20:
                y = np.zeros(20, np.int64)
                y[k] = 1
                S.append((b, end + begin, y))
    return S


# ------------------------------------------------------------ embeddings
class UnmaskedCache:
    """PalmTree mean over all 20 positions (padding included), as eval_utils.encode."""

    def __init__(self, path):
        self.path, self.index, self.vecs = Path(path), {}, np.zeros((0, 128), np.float32)
        if self.path.exists():
            z = np.load(self.path, allow_pickle=True)
            self.index = {s: i for i, s in enumerate(z["keys"].tolist())}
            self.vecs = z["vecs"]
        self.pt = None

    def lookup(self, texts):
        new = sorted({t for t in texts if t not in self.index})
        if new:
            if self.pt is None:
                self.pt = PalmTree()
            vs = []
            for i in range(0, len(new), 512):
                seq, seg = self.pt._tokenize(new[i:i + 512])
                with torch.no_grad():
                    vs.append(self.pt.model(seq, seg).mean(1).numpy())
            base = len(self.vecs)
            self.vecs = np.concatenate([self.vecs, np.concatenate(vs).astype(np.float32)])
            for i, t in enumerate(new):
                self.index[t] = base + i
        return self.vecs[[self.index[t] for t in texts]]

    def save(self):
        keys = np.empty(len(self.index), dtype=object)
        for s, i in self.index.items():
            keys[i] = s
        np.savez_compressed(self.path, keys=keys, vecs=self.vecs)


def unk_rate(texts, vocab):
    toks = [w for t in texts for w in t.split()]
    return sum(w not in vocab.stoi for w in toks) / max(len(toks), 1)


# ------------------------------------------------------------ the released model
class RepoNN(nn.Module):
    """train.py class NN, vectorized over the batch.  aligned=False reproduces the release."""

    def __init__(self, aligned=False, hidden=128, seq=20):
        super().__init__()
        self.aligned, self.h, self.T = aligned, hidden, seq
        self.lstm_cell_forward = nn.LSTMCell(hidden, hidden)
        self.lstm_cell_backward = nn.LSTMCell(hidden, hidden)
        self.lstm_cell = nn.LSTMCell(hidden * 2, hidden * 2)
        self.linear = nn.Linear(hidden * 2, 2)

    def _init(self, B, H):
        return [torch.nn.init.kaiming_normal_(torch.zeros(B, H)) for _ in range(2)]

    def forward(self, x):                              # x (B, 20, 128)
        B = x.shape[0]
        hf, cf = self._init(B, self.h)
        hb, cb = self._init(B, self.h)
        hl, cl = self._init(B, 2 * self.h)
        fwd, bwd = [], []
        for i in range(self.T):
            hf, cf = self.lstm_cell_forward(x[:, i], (hf, cf))
            fwd.append(hf)
        for i in reversed(range(self.T)):
            hb, cb = self.lstm_cell_backward(x[:, i], (hb, cb))
            bwd.append(hb)                             # bwd[0] belongs to position 19
        if self.aligned:
            bwd = bwd[::-1]                            # B2: position i gets its own backward state
        outs = []
        for f, b in zip(fwd, bwd):
            hl, cl = self.lstm_cell(torch.cat((f, b), 1), (hl, cl))
            outs.append(hl)
        return self.linear(torch.stack(outs, 1))      # (B, 20, 2)


def window_scores(model, X, Y):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(X[i:i + 2000])) for i in range(0, len(X), 2000)])
    loss = F.cross_entropy(logits.reshape(-1, 2), torch.from_numpy(Y).reshape(-1)).item()
    pred = logits.argmax(-1).numpy() == 1
    y = Y == 1
    r = MT.prf((pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum())
    r["loss"] = loss
    r["accuracy"] = float((pred == y).mean())
    return r


def train_repo(Xtr, Ytr, Xva, Yva, aligned, seed, epochs=49, verbose=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RepoNN(aligned)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=10, min_lr=1e-6)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(Xtr))
        for b in range(0, len(perm), 500):
            i = perm[b:b + 500]
            logits = model(torch.from_numpy(Xtr[i]))
            # nn.CrossEntropyLoss() per sample = mean over its 20 positions; summed over the batch
            loss = F.cross_entropy(logits.reshape(-1, 2), torch.from_numpy(Ytr[i]).reshape(-1),
                                   reduction="sum") / 20
            opt.zero_grad()
            loss.backward()
            opt.step()
        vs = window_scores(model, Xva, Yva)
        sched.step(vs["loss"] * len(Xva))
        hist.append(dict(epoch=ep, val_f1=vs["f1"], val_loss=vs["loss"], lr=opt.param_groups[0]["lr"]))
        if verbose and (ep % 7 == 0 or ep == 1):
            print(f"{verbose} epoch {ep:2d}  val P {vs['precision']:.3f} R {vs['recall']:.3f} "
                  f"F1 {vs['f1']:.3f}  lr {opt.param_groups[0]['lr']:.0e}", flush=True)
    return model, hist


# ------------------------------------------------------------ B4 whole-binary scan
def scan_binary(model, E):
    """20-instruction windows every 10 instructions; instruction j is judged by the
    window in which it sits at positions 5-14 (edges: first/last window)."""
    n = len(E)
    if n < 20:
        return np.zeros(n, np.float32)
    starts = list(range(0, n - 19, 10))
    if starts[-1] != n - 20:
        starts.append(n - 20)
    X = np.stack([E[s:s + 20] for s in starts]).astype(np.float32)
    model.eval()
    with torch.no_grad():
        P = torch.softmax(model(torch.from_numpy(X)), -1)[..., 1].numpy()
    out = np.zeros(n, np.float32)
    S = np.array(starts)
    for j in range(n):
        cand = S[(S <= j) & (j < S + 20)]
        s = cand[np.argmin(np.abs(j - cand - 9.5))]          # = positions 5-14 for interior windows
        out[j] = P[list(starts).index(s), j - s]
    return out


def scan_score(model, bins, fmt, cache):
    items, probs = [], []
    for b in bins:
        E = cache.lookup(b[fmt])
        p = scan_binary(model, E)
        items.append(dict(Y=np.isin(b["offs"], b["starts"]).astype(int), M=b["mask"], config=b["config"]))
        probs.append(p)
    return MT.score_by_config(items, probs, 0.5)


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    tr_bins = load_functions(D.ALL_TAGS, "train")
    te_bins = load_functions(D.ALL_TAGS, "test")
    # json_iterator.split(): first 10,000 samples, shuffle, 10% validation
    pool = repo_windows(tr_bins, rng)[:10000]
    rng.shuffle(pool)
    nva = int(0.1 * len(pool))
    va, tr = pool[:nva], pool[nva:]
    te = repo_windows(te_bins, rng)
    print(f"windows: train {len(tr)}  val {len(va)}  test (unseen programs) {len(te)}  "
          f"[{time.time() - t0:.0f}s]", flush=True)

    from palmtree_vocab import WordVocab
    vocab = WordVocab.load_vocab(str(ROOT / "palmtree/vocab"))
    res = {"n_windows": dict(train=len(tr), val=len(va), test=len(te))}
    sample_txt = [t for b in te_bins[:40] for t in b["repo"]]
    sample_pt = [t for b in te_bins[:40] for t in b["palmtree"]]
    res["unk_token_rate"] = dict(repo=unk_rate(sample_txt, vocab), palmtree=unk_rate(sample_pt, vocab))
    print("unknown-token rate", res["unk_token_rate"], flush=True)
    res["token_examples"] = [dict(repo=r, palmtree=p) for r, p in zip(te_bins[0]["repo"][60:66], te_bins[0]["palmtree"][60:66])]

    caches = {k: UnmaskedCache(v) for k, v in CACHE.items()}
    emb = {}
    for fmt in ("repo", "palmtree"):
        c = caches[fmt]
        emb[fmt] = {name: (np.stack([c.lookup([b[fmt][i] for i in idx]) for (b, idx, _) in S]).astype(np.float32),
                           np.stack([y for (_, _, y) in S])) for name, S in (("tr", tr), ("va", va), ("te", te))}
        c.save()
        print(f"embedded {fmt} format  [{time.time() - t0:.0f}s]", flush=True)

    configs = {"B1": ("repo", False), "B2": ("repo", True), "B3": ("palmtree", False), "B2+B3": ("palmtree", True)}
    models = {}
    for name, (fmt, aligned) in configs.items():
        runs = []
        for sd in SEEDS:
            E = emb[fmt]
            model, hist = train_repo(E["tr"][0], E["tr"][1], E["va"][0], E["va"][1], aligned, sd,
                                     verbose=f"{name} seed{sd}")
            runs.append(dict(val=window_scores(model, *E["va"]), test_windows=window_scores(model, *E["te"]),
                             history=hist))
            if sd == 0:
                models[name] = model
            print(f"{name} seed{sd}: val F1 {runs[-1]['val']['f1']:.4f}  unseen-program windows F1 "
                  f"{runs[-1]['test_windows']['f1']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        res[name] = runs
        OUT.write_text(json.dumps(res, indent=1, default=float))

    # B4: every variant on whole unseen binaries (the draft's B4 uses the best one; we report all)
    res["B4"] = {}
    for name, (fmt, _) in configs.items():
        r = scan_score(models[name], te_bins, fmt, caches[fmt])
        res["B4"][name] = {k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in d.items()} for k, d in r.items()}
        print(f"B4 whole-binary scan with {name}: P {r['all']['precision']:.3f} R {r['all']['recall']:.3f} "
              f"F1 {r['all']['f1']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    for c in caches.values():
        c.save()
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
