"""Evaluation: precision / recall / F1 of predicted function *starts* (exact byte match)."""
import numpy as np


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(precision=p, recall=r, f1=f, tp=int(tp), fp=int(fp), fn=int(fn))


def score(items, probs_list, thr=0.5):
    tp = fp = fn = 0
    for it, p in zip(items, probs_list):
        m = it["M"]
        pred = (p >= thr) & m
        y = (it["Y"] == 1) & m
        tp += int((pred & y).sum())
        fp += int((pred & ~y).sum())
        fn += int((~pred & y).sum())
    return prf(tp, fp, fn)


def score_by_config(items, probs_list, thr=0.5):
    out = {}
    for cfg in sorted({it["config"] for it in items}):
        idx = [i for i, it in enumerate(items) if it["config"] == cfg]
        out[cfg] = score([items[i] for i in idx], [probs_list[i] for i in idx], thr)
    out["all"] = score(items, probs_list, thr)
    return out


def best_threshold(items, probs_list):
    """Pick the decision threshold that maximizes F1 (done on the validation split)."""
    y = np.concatenate([it["Y"][it["M"]] for it in items])
    p = np.concatenate([pr[it["M"]] for it, pr in zip(items, probs_list)])
    best = (0.5, -1)
    for t in np.linspace(0.05, 0.95, 37):
        pred = p >= t
        tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = (~pred & (y == 1)).sum()
        f = prf(tp, fp, fn)["f1"]
        if f > best[1]:
            best = (float(t), f)
    return best[0]


def pr_curve(items, probs_list, n=60):
    y = np.concatenate([it["Y"][it["M"]] for it in items])
    p = np.concatenate([pr[it["M"]] for it, pr in zip(items, probs_list)])
    pts = []
    for t in np.concatenate([np.linspace(0.001, 0.05, 10), np.linspace(0.05, 0.999, n)]):
        pred = p >= t
        r = prf((pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum())
        pts.append((float(t), r["precision"], r["recall"]))
    return pts
