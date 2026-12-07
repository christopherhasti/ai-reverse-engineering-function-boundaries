"""
Non-deep-learning baselines (for comparison in the report).

1. HEURISTIC  - what a rule-based disassembler does on a linear sweep:
   an instruction starts a function if it is not padding and
     (a) it follows alignment padding that follows a terminator
         (ret / jmp / ud2 / hlt, or a call to a no-return function), or
     (b) it matches a classic prologue: `push rbp; mov rbp, rsp`, or `endbr64`.
2. GBT        - gradient-boosted decision trees on hand-crafted context features
   (mnemonics of the 3 previous / 3 next instructions, operand pattern,
   "preceded by padding", byte alignment).  A stand-in for pre-DL learned
   approaches such as ByteWeight.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import data as D

PAD = ("nop", "int3", "xchg ax ax")
TERM = {"ret", "jmp", "ud2", "hlt"}


def _items(samples):
    return [dict(Y=np.isin(s["ins_off"], s["starts"]).astype(np.int64), M=s["mask"][s["ins_off"]],
                 POS=s["ins_off"], name=s["name"], config=s.get("config", ""), txt=s["ins_txt"])
            for s in samples]


def _is_pad(t):
    return t.startswith(PAD)


def heuristic_probs(txt, cet=True):
    """Rule set chosen on the training split (best F1 of 8 variants, see README)."""
    n = len(txt)
    out = np.zeros(n, dtype=np.float32)
    mn = [t.split()[0] for t in txt]
    for i in range(n):
        if _is_pad(txt[i]):
            continue
        j = i - 1
        padded = False
        while j >= 0 and _is_pad(txt[j]):
            j -= 1
            padded = True
        if j < 0:
            out[i] = 1                                   # first instruction of .text
        elif padded and (mn[j] in TERM or mn[j] == "call"):
            out[i] = 1                                   # alignment padding after a terminator
        elif txt[i] == "push rbp" and i + 1 < n and txt[i + 1] == "mov rbp rsp":
            out[i] = 1                                   # frame-pointer prologue
        elif cet and mn[i] == "endbr64":
            out[i] = 1                                   # CET landing pad
    return out


def run_heuristic(samples):
    items = _items(samples)
    return items, [heuristic_probs(it["txt"]) for it in items]


# ------------------------------------------------------------------- GBT
class GBTBaseline:
    K = 3

    def __init__(self, train_samples):
        from collections import Counter
        c = Counter(t.split()[0] for s in train_samples for t in s["ins_txt"])
        self.mn = {m: i + 1 for i, (m, _) in enumerate(c.most_common(250))}
        c2 = Counter(D.operand_pattern(t) for s in train_samples for t in s["ins_txt"])
        self.op = {m: i + 1 for i, (m, _) in enumerate(c2.most_common(250))}
        items = _items(train_samples)
        X = np.concatenate([self.features(it) for it in items])
        y = np.concatenate([it["Y"] for it in items])
        m = np.concatenate([it["M"] for it in items])
        ncat = 2 * self.K + 2
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                  categorical_features=list(range(ncat)),
                                                  class_weight={0: 1, 1: 5}, random_state=0)
        self.clf.fit(X[m], y[m])

    def features(self, it):
        txt = it["txt"]
        n = len(txt)
        mn = np.array([self.mn.get(t.split()[0], 0) for t in txt])
        op = np.array([self.op.get(D.operand_pattern(t), 0) for t in txt])
        pad = np.array([_is_pad(t) for t in txt])
        cols = []
        for k in range(-self.K, self.K + 1):
            idx = np.clip(np.arange(n) + k, 0, n - 1)
            v = mn[idx].copy()
            v[(np.arange(n) + k < 0) | (np.arange(n) + k >= n)] = 0
            cols.append(v)
        cols.append(op)
        prev_pad = np.r_[False, pad[:-1]]
        cols += [prev_pad.astype(int), (it["POS"] % 16 == 0).astype(int), it["POS"] % 16]
        return np.stack(cols, 1).astype(np.float64)

    def predict(self, samples):
        items = _items(samples)
        return items, [self.clf.predict_proba(self.features(it))[:, 1] for it in items]
