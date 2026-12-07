#!/usr/bin/env python3
"""Generates demo.ipynb (the presentation walkthrough)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# AI for Reverse Engineering: Function Boundary Identification
*Handbook "AI for Cybersecurity", Chapter 2: reproduction & extension*

**Problem.** Given only the raw bytes of a *stripped* binary's `.text` section, find where every function begins.
This is step zero of reverse engineering: CFI hardening, binary rewriting, malware analysis, and decompilation all need it.

**Pipeline (handbook Fig. 1.1):** raw data (compile C programs) → annotation (symbol table gives labels) →
processing (disassemble + normalize) → embedding (bytes / opcodes / **PalmTree**) → BiLSTM sequence tagger → evaluation.

This notebook runs in about a minute using the trained checkpoints in `checkpoints/`.
""")
code("""
import sys, json, pickle, subprocess, numpy as np, pandas as pd, torch
from pathlib import Path
from IPython.display import Image, Markdown, display
ROOT = Path('.').resolve(); sys.path.insert(0, str(ROOT / 'src'))
import data as D, metrics as MT, baselines as B
from elfdata import load_binary, disassemble, normalize
pd.set_option('display.width', 160)
""")
md("## 1. Raw data & annotation\n232+ open-source C programs (TheAlgorithms/C, lua, zlib, lz4, chibicc, cJSON, ...) compiled with **gcc and clang at -O0…-O3** = 8 configurations. Ground truth comes from the unstripped ELF symbol table; the split is by *program*, so test programs are never seen in training.")
code("""
stats = json.loads((ROOT / 'results/tables/dataset_stats.json').read_text())
pd.DataFrame(stats).T
""")
md("## 2. What the model sees: one function boundary\nBytes around the start of a function in a gcc -O2 binary. Label 1 = first byte of a function (handbook Fig. 2.1).")
code("""
S = D.load_samples(['gcc_O2'], 'test')
s = next(x for x in S if x['name'] == 'zlib_minigzip')
off = int(s['starts'][5]); name = s['func_names'][off]
window = s['text'][off-12: off+10]
labels = np.isin(np.arange(off-12, off+10), s['starts']).astype(int)
print(f'function {name!r} starts at .text+0x{off:x}')
print('bytes :', ' '.join(f'{b:02x}' for b in window))
print('labels:', ' '.join(f'{l:>2}' for l in labels))
print('\\n8-bit binary encoding of the first 3 bytes of the function (Shin et al., handbook Fig. 2.2):')
print(' '.join(f'{b:08b}' for b in s['text'][off:off+3]))
""")
md("## 3. Data processing: disassemble + normalize into PalmTree tokens\nPalmTree treats each instruction as a sentence. Addresses become `address`, so the vocabulary generalizes across binaries.")
code("""
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
md_ = Cs(CS_ARCH_X86, CS_MODE_64)
i = int(np.searchsorted(s['ins_off'], off))
for j in range(i-4, i+5):
    o = int(s['ins_off'][j]); raw = next(md_.disasm_lite(s['text'][o:o+15].tobytes(), o))
    mark = '>> START' if o in set(s['starts'].tolist()) else ''
    print(f"{o:6x}  {raw[2]+' '+raw[3]:<36} -> {s['ins_txt'][j]:<34} {mark}")
""")
md("## 4. Embedding: the pre-trained PalmTree transformer\nA 12-layer BERT-style model (3.2M params) pre-trained on x86-64 with masked-LM, context-window and def-use prediction. Similar instructions land close together:")
code("""
from palmtree_embed import EmbeddingCache
cache = EmbeddingCache()
probe = ['push rbp', 'push rbx', 'push r12', 'pop rbp', 'ret', 'mov rbp rsp', 'sub rsp 0x18',
         'add rsp 0x18', 'call address', 'jmp address', 'nop', 'xor eax eax']
E = cache.lookup(probe); E = E / np.linalg.norm(E, axis=1, keepdims=True)
pd.DataFrame(E @ E.T, index=probe, columns=probe).round(2)
""")
code("""
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
allS = D.load_samples(['gcc_O2', 'clang_O2'], 'train')
txt = pd.Series([t for x in allS for t in x['ins_txt']]).value_counts().head(400).index.tolist()
X = PCA(2).fit_transform(cache.lookup(txt))
groups = [('push/pop', ('push', 'pop')), ('control flow', ('j', 'call', 'ret')),
          ('arith/logic', ('add', 'sub', 'xor', 'and', 'or', 'imul', 'shl', 'shr', 'sar', 'cmp', 'test')),
          ('SSE/float', ('movs', 'movap', 'movup', 'cvt', 'pxor', 'mulsd', 'addsd', 'divsd')),
          ('mov/lea', ('mov', 'lea'))]          # order matters: 'movsd' is SSE before generic 'mov'
cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
def group_of(t):
    m = t.split()[0]
    for g, pre in groups:
        if m.startswith(pre) and not (g == 'SSE/float' and m in ('movsx', 'movsxd', 'movsb', 'movsq')):
            return g
fig, ax = plt.subplots(figsize=(6, 4))
for (g, _), c in zip(groups, cols):
    idx = [k for k, t in enumerate(txt) if group_of(t) == g]
    ax.scatter(X[idx, 0], X[idx, 1], s=14, color=c, label=g, alpha=.85)
ax.legend(fontsize=8); ax.set_title('PalmTree embeddings of the 400 most frequent instructions (PCA)')
fig.savefig('results/figures/fig10_palmtree_pca.png', dpi=200, bbox_inches='tight'); plt.show()
""")
md("## 5. Model: PalmTree embeddings → 2-layer BiLSTM → per-instruction classifier\nWeighted cross-entropy (positive weight 5) handles the extreme class imbalance (~1.5% of instructions are function starts; handbook Sec. 2.5). The decision threshold is tuned on the validation split.")
code("""
import train as T
model, info = T.load('checkpoints/palmtree.pt')
print(model); print('trainable params:', sum(p.numel() for p in model.parameters()), '| threshold:', round(info['threshold'], 3))
""")
md("## 6. Results\nAll numbers are on held-out test programs; F1 counts exact function-start matches.")
code("""
for t in ['table_main_overall.md', 'table_main_by_config.md']:
    display(Markdown((ROOT / 'results/tables' / t).read_text()))
display(Image('results/figures/fig1_f1_by_config.png', width=900))
""")
code("""
display(Image('results/figures/fig3_training_curves.png', width=800))
display(Image('results/figures/fig4_precision_recall.png', width=420))
""")
md("### Generalization (handbook Sec. 2.9: *a model trained on one platform usually could not be generalized*)")
code("""
display(Image('results/figures/fig5_cross_optimization.png', width=900))
display(Image('results/figures/fig6_cross_compiler.png', width=420))
""")
md("### A pitfall in the handbook repo's data preparation\n`datapreprocess.py` builds 20-instruction windows from the *end and start of the same function*, always with exactly one boundary at position 5–15. Scores on those windows overstate real-world performance:")
code("""
e4 = json.loads((ROOT / 'results/raw/E4_repo_sampling.json').read_text())
display(Image('results/figures/fig7_repo_sampling_pitfall.png', width=420))
""")
md("### Intel CET makes the problem easy (on modern binaries)")
code("display(Image('results/figures/fig8_cet_effect.png', width=420)); display(Image('results/figures/fig9_error_analysis.png', width=800))")
md("## 7. Live demo: a stripped binary the model has never seen\n`demo/sample.c` has a no-return function, multiple returns, a jump table, loops and function-pointer-only callees. Compile it, strip it, and recover its functions:")
code("""
out = subprocess.run([sys.executable, 'demo.py', 'demo/sample.c', '--model', 'all'], capture_output=True, text=True)
import re; print(re.sub(r'\\x1b\\[[0-9;]*m', '', out.stdout))
""")
md("""
## 8. Key insights
1. **Pre-trained embeddings help most where the problem is hard.** At -O0 every approach is near-perfect; with optimization (no frame-pointer prologue, padding inside functions, tail calls) PalmTree + BiLSTM stays well ahead of rules and trees.
2. **Most remaining errors are compiler idioms that really are ambiguous:** jump-table cases compiled into aligned `lea; ret` blocks, and functions that follow a call to a no-return function.
3. **Generalization is the open problem:** a model trained on one optimization level or compiler loses accuracy on another; training on a mix fixes most of that.
4. **How you build the dataset matters as much as the model:** the repo's synthetic windows give an optimistic picture; evaluate on whole binaries.
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "demo.ipynb")
print("wrote demo.ipynb")
