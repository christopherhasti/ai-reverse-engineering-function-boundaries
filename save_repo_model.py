#!/usr/bin/env python3
"""Re-trains the handbook's released model (B1, seed 0) exactly as in repo_replication.py
and saves it to checkpoints/repo_b1.pt so demo.py can show it live."""
import sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import repo_replication as R
import data as D
t0 = time.time()
rng = np.random.default_rng(0)
tr_bins = R.load_functions(D.ALL_TAGS, "train")
pool = R.repo_windows(tr_bins, rng)[:10000]
rng.shuffle(pool)
nva = int(0.1 * len(pool)); va, tr = pool[:nva], pool[nva:]
c = R.UnmaskedCache(R.CACHE["repo"])
E = lambda S: (np.stack([c.lookup([b["repo"][i] for i in idx]) for (b, idx, _) in S]).astype(np.float32),
               np.stack([y for (_, _, y) in S]))
(Xtr, Ytr), (Xva, Yva) = E(tr), E(va)
model, hist = R.train_repo(Xtr, Ytr, Xva, Yva, aligned=False, seed=0, verbose="B1 seed0")
vs = R.window_scores(model, Xva, Yva)
print(f"val F1 {vs['f1']:.4f}  ({time.time()-t0:.0f}s)")
torch.save(dict(state_dict=model.state_dict(), aligned=False, val=vs), ROOT / "checkpoints/repo_b1.pt")
print("saved checkpoints/repo_b1.pt")
