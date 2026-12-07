#!/usr/bin/env python3
"""Builds every figure (results/figures/*.png + .pdf) and table (results/tables/*.md + .tex)
from results/raw/*.json.  Figures are sized for an IEEE column (3.5 in) or full width (7.16 in)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW, FIG, TAB = ROOT / "results/raw", ROOT / "results/figures", ROOT / "results/tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

# validated categorical palette (fixed order = fixed identity)
COL = {"heuristic": "#2a78d6", "gbt": "#eb6834", "byte": "#1baf7a", "opcode": "#eda100", "palmtree": "#e87ba4"}
HATCH = {"heuristic": "", "gbt": "//", "byte": "..", "opcode": "\\\\", "palmtree": "xx"}
LABEL = {"heuristic": "Heuristic rules", "gbt": "Gradient-boosted trees", "byte": "Byte Bi-RNN (Shin)",
         "opcode": "Opcode BiLSTM", "palmtree": "PalmTree + BiLSTM"}
ORDER = ["heuristic", "gbt", "byte", "opcode", "palmtree"]
CFGS = [f"{c}_O{i}" for c in ("gcc", "clang") for i in range(4)]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def load(name):
    p = RAW / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)
    print("figure", name)


def mean_std(runs, cfg, metric):
    v = [r[cfg][metric] for r in runs]
    return float(np.mean(v)), float(np.std(v))


def fig_main(e1):
    m = e1["models"]
    # ---- table: overall P/R/F1 (mean ± std over seeds)
    rows = []
    for k in ORDER:
        runs = m[k]["runs"]
        cells = [mean_std(runs, "all", x) for x in ("precision", "recall", "f1")]
        rows.append((LABEL[k], len(runs), cells))
    md = ["| Approach | seeds | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lccc}", r"\hline", r"Approach & Precision & Recall & F1 \\", r"\hline"]
    for name, n, cells in rows:
        fmt = lambda c: f"{c[0]:.3f}" + (f" ± {c[1]:.3f}" if n > 1 else "")  # noqa: E731
        fmtt = lambda c: f"{c[0]:.3f}" + (f" $\\pm$ {c[1]:.3f}" if n > 1 else "")  # noqa: E731
        md.append(f"| {name} | {n} | " + " | ".join(fmt(c) for c in cells) + " |")
        tex.append(f"{name} & " + " & ".join(fmtt(c) for c in cells) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    (TAB / "table_main_overall.md").write_text("\n".join(md) + "\n")
    (TAB / "table_main_overall.tex").write_text("\n".join(tex) + "\n")
    # ---- table: F1 per configuration
    md = ["| Approach | " + " | ".join(CFGS) + " |", "|---|" + "---|" * len(CFGS)]
    tex = [r"\begin{tabular}{l" + "c" * len(CFGS) + "}", r"\hline",
           "Approach & " + " & ".join(c.replace("_", " -") for c in CFGS) + r" \\", r"\hline"]
    for k in ORDER:
        v = [mean_std(m[k]["runs"], c, "f1")[0] for c in CFGS]
        md.append(f"| {LABEL[k]} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        tex.append(f"{LABEL[k]} & " + " & ".join(f"{x:.3f}" for x in v) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    (TAB / "table_main_by_config.md").write_text("\n".join(md) + "\n")
    (TAB / "table_main_by_config.tex").write_text("\n".join(tex) + "\n")

    # ---- figure: F1 by configuration, grouped bars
    fig, ax = plt.subplots(figsize=(7.16, 2.4))
    x = np.arange(len(CFGS)); w = 0.16
    for i, k in enumerate(ORDER):
        mu = [mean_std(m[k]["runs"], c, "f1")[0] for c in CFGS]
        sd = [mean_std(m[k]["runs"], c, "f1")[1] for c in CFGS]
        ax.bar(x + (i - 2) * w, mu, w * 0.88, yerr=sd if len(m[k]["runs"]) > 1 else None, color=COL[k],
               hatch=HATCH[k], edgecolor="white", linewidth=0.3, label=LABEL[k], error_kw=dict(lw=0.6, ecolor=INK2))
    for j, c in enumerate(CFGS):                      # make near-zero bars visible
        v = mean_std(m["heuristic"]["runs"], c, "f1")[0]
        if v < 0.05:
            ax.text(j - 2 * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=6, color=INK, rotation=90)
    ax.set_xticks(x, [c.replace("_", " -") for c in CFGS]); ax.set_ylabel("F1 (function starts)")
    ax.set_ylim(0, 1.05); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=7)
    save(fig, "fig1_f1_by_config")

    # ---- figure: overall P/R/F1
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    mets = ["precision", "recall", "f1"]; x = np.arange(3)
    for i, k in enumerate(ORDER):
        mu = [mean_std(m[k]["runs"], "all", t)[0] for t in mets]
        ax.bar(x + (i - 2) * 0.16, mu, 0.14, color=COL[k], hatch=HATCH[k], edgecolor="white", lw=0.3, label=LABEL[k])
    ax.set_xticks(x, ["Precision", "Recall", "F1"]); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    save(fig, "fig2_overall_prf")

    # ---- figure: training curves
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.2))
    for k in ("byte", "opcode", "palmtree"):
        h = m[k]["history"][0]
        ep = [r["epoch"] for r in h]
        axs[0].plot(ep, [r["train_loss"] for r in h], color=COL[k], lw=2, marker="o", ms=4, label=LABEL[k])
        axs[1].plot(ep, [r["val_f1"] for r in h], color=COL[k], lw=2, marker="o", ms=4, label=LABEL[k])
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("training loss (weighted CE)"); axs[0].set_yscale("log")
    axs[1].set_xlabel("epoch"); axs[1].set_ylabel("validation F1"); axs[1].legend(fontsize=7)
    save(fig, "fig3_training_curves")

    # ---- figure: precision-recall curves
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k in ("gbt", "byte", "opcode", "palmtree"):
        pts = [(r, p) for _, p, r in m[k]["pr"] if p > 0]
        pts.sort()
        ax.plot([a for a, _ in pts], [b for _, b in pts], color=COL[k], lw=2, label=LABEL[k])
    hr = m["heuristic"]["runs"][0]["all"]
    ax.plot(hr["recall"], hr["precision"], "o", ms=7, color=COL["heuristic"], mec="white", label=LABEL["heuristic"])
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0.5, 1.01); ax.set_ylim(0, 1.02)
    ax.grid(True, axis="both"); ax.legend(fontsize=6, loc="lower left")
    save(fig, "fig4_precision_recall")

    # ---- error analysis
    ea = e1.get("error_analysis")
    if ea:
        fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.0), gridspec_kw=dict(wspace=0.75))
        for ax, key, title in ((axs[0], "false_negatives", "Missed starts (FN)"),
                               (axs[1], "false_positives", "Spurious starts (FP)")):
            d = sorted(ea[key].items(), key=lambda t: t[1])
            ax.barh([a for a, _ in d], [b for _, b in d], color=COL["palmtree"], height=0.6)
            for i, (_, v) in enumerate(d):
                ax.text(v, i, f" {v}", va="center", fontsize=7, color=INK)
            ax.set_title(title, fontsize=8, color=INK); ax.grid(True, axis="x"); ax.grid(False, axis="y")
            ax.set_xlabel("count (all test configs)")
            ax.set_xlim(0, max(b for _, b in d) * 1.18)
        save(fig, "fig9_error_analysis")


def fig_cross_opt(e2):
    kinds = [k for k in ("byte", "opcode", "palmtree") if k in e2]
    fig, axs = plt.subplots(1, len(kinds), figsize=(7.16, 2.4), gridspec_kw=dict(wspace=0.12))
    opts = [f"gcc_O{i}" for i in range(4)]
    md = []
    for ax, k in zip(np.atleast_1d(axs), kinds):
        M = np.array([[e2[k][tr][te] for te in opts] for tr in opts])
        im = ax.imshow(M, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.6 else INK)
        ax.set_xticks(range(4), [o[-2:] for o in opts]); ax.set_yticks(range(4), [o[-2:] for o in opts])
        ax.set_xlabel("test on gcc -O?"); ax.set_title(LABEL[k], fontsize=8)
        if k == kinds[0]:
            ax.set_ylabel("train on gcc -O?")
        else:
            ax.set_yticklabels([])
        ax.grid(False)
        md += [f"\n**{LABEL[k]}** (rows = train, cols = test, F1)\n", "| train \\ test | " + " | ".join(opts) + " |",
               "|---|" + "---|" * 4] + [f"| {opts[i]} | " + " | ".join(f"{x:.3f}" for x in M[i]) + " |" for i in range(4)]
    fig.colorbar(im, ax=axs, shrink=0.8, label="F1")
    save(fig, "fig5_cross_optimization")
    (TAB / "table_cross_optimization.md").write_text("\n".join(md) + "\n")


def fig_cross_compiler(e3):
    kinds = [k for k in ("byte", "opcode", "palmtree") if k in e3]
    groups = ["gcc->gcc", "gcc->clang", "clang->clang", "clang->gcc"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = np.arange(len(groups))
    for i, k in enumerate(kinds):
        v = [e3[k][g]["f1"] for g in groups]
        ax.bar(x + (i - 1) * 0.26, v, 0.24, color=COL[k], hatch=HATCH[k], edgecolor="white", lw=0.3, label=LABEL[k])
    ax.set_xticks(x, [g.replace("->", "→") for g in groups], fontsize=7); ax.set_ylabel("F1"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "fig6_cross_compiler")
    md = ["| Model | " + " | ".join(groups) + " |", "|---|" + "---|" * 4]
    md += [f"| {LABEL[k]} | " + " | ".join(f"{e3[k][g]['f1']:.3f}" for g in groups) + " |" for k in kinds]
    (TAB / "table_cross_compiler.md").write_text("\n".join(md) + "\n")


def fig_repo_sampling(e4):
    keys = [("repo_model_on_repo_windows", "Repo-style\nmodel on its\nown windows"),
            ("repo_model_on_real_binaries", "Repo-style\nmodel on\nreal binaries"),
            ("real_model_on_real_binaries", "Our model\non real\nbinaries")]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = np.arange(len(keys))
    for i, (met, c) in enumerate((("precision", "#2a78d6"), ("recall", "#eb6834"), ("f1", "#1baf7a"))):
        v = [(e4[k]["all"] if "all" in e4[k] else e4[k])[met] for k, _ in keys]
        ax.bar(x + (i - 1) * 0.26, v, 0.24, color=c, label=met.capitalize() if met != "f1" else "F1",
               hatch=["", "//", ".."][i], edgecolor="white", lw=0.3)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * 0.26, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=5.5, color=INK)
    ax.set_xticks(x, [l for _, l in keys], fontsize=6.5); ax.set_ylim(0, 1.12)
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save(fig, "fig7_repo_sampling_pitfall")


def fig_cet(e5):
    kinds = [k for k in ("endbr64_only_rule", "heuristic", "gbt", "byte", "opcode", "palmtree") if k in e5]
    LABEL["endbr64_only_rule"] = "endbr64-only rule"
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(len(kinds))
    a = [e5[k]["gcc_O2"]["f1"] for k in kinds]; b = [e5[k]["gcc_O2_cet"]["f1"] for k in kinds]
    ax.bar(x - 0.18, a, 0.34, color="#2a78d6", label="gcc -O2 (no CET)")
    ax.bar(x + 0.18, b, 0.34, color="#eb6834", hatch="//", edgecolor="white", lw=0.3, label="gcc -O2 + CET (endbr64)")
    SHORT = {"endbr64_only_rule": "endbr64\nrule only", "heuristic": "Heuristic\nrules", "gbt": "GBT",
             "byte": "Byte\nBi-RNN", "opcode": "Opcode\nBiLSTM", "palmtree": "PalmTree\n+BiLSTM"}
    ax.set_xticks(x, [SHORT[k] for k in kinds], fontsize=6)
    ax.text(x[0] - 0.18, 0.02, "0.00", ha="center", fontsize=5.5, color=INK2, rotation=90)
    ax.set_ylabel("F1"); ax.set_ylim(0, 1.1); ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
    save(fig, "fig8_cet_effect")
    md = ["| Approach | gcc -O2 F1 | gcc -O2 + CET F1 |", "|---|---|---|"]
    md += [f"| {LABEL[k]} | {e5[k]['gcc_O2']['f1']:.3f} | {e5[k]['gcc_O2_cet']['f1']:.3f} |" for k in kinds]
    if "heuristic_no_endbr_rule" in e5:
        h = e5["heuristic_no_endbr_rule"]
        md.append(f"| Heuristic without endbr64 rule | {h['gcc_O2']['f1']:.3f} | {h['gcc_O2_cet']['f1']:.3f} |")
    (TAB / "table_cet.md").write_text("\n".join(md) + "\n")


def fig_dataset():
    st = json.loads((TAB / "dataset_stats.json").read_text())
    md = ["| Config | Binaries | Functions | .text bytes | Instructions |", "|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lrrrr}", r"\hline", r"Config & Binaries & Functions & Bytes & Instructions \\", r"\hline"]
    for k in CFGS + ["gcc_O2_cet"]:
        s = st[k]
        md.append(f"| {k} | {s['binaries']} | {s['functions']:,} | {s['bytes']:,} | {s['instructions']:,} |")
        tex.append(f"{k.replace('_', ' -')} & {s['binaries']} & {s['functions']:,} & {s['bytes']:,} & {s['instructions']:,} \\\\")
    tot = {m: sum(st[k][m] for k in CFGS) for m in ("binaries", "functions", "bytes", "instructions")}
    md.append(f"| **total (8 main configs)** | {tot['binaries']} | {tot['functions']:,} | {tot['bytes']:,} | {tot['instructions']:,} |")
    tex += [r"\hline", f"Total & {tot['binaries']} & {tot['functions']:,} & {tot['bytes']:,} & {tot['instructions']:,} \\\\",
            r"\hline", r"\end{tabular}"]
    (TAB / "table_dataset.md").write_text("\n".join(md) + "\n")
    (TAB / "table_dataset.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    fig_dataset()
    for name, fn in (("E1_main", fig_main), ("E2_cross_opt", fig_cross_opt), ("E3_cross_compiler", fig_cross_compiler),
                     ("E4_repo_sampling", fig_repo_sampling), ("E5_cet", fig_cet)):
        d = load(name)
        if d:
            fn(d)
        else:
            print("skip (not run yet):", name)
