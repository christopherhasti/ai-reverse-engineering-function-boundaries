# AI for Reverse Engineering: Function Boundary Identification

**Ashton Bassett · Christopher Hastings** · CS 540, Boise State University · December 2026

- **Quick demo:** `python demo.py data/bin/gcc_O2/chibicc --model compare` (see "Running the demo" below)

Code for our group project on Chapter 2 of *AI for Cybersecurity: A Handbook of Use Cases*
(PSU Cyber Security Lab). This is a complete, runnable reimplementation and extension of the
chapter's function-boundary use case. The handbook repo (`Chapter2-DL-for-Reverse-Engineering/FunBoundary`)
ships the model code and the pretrained PalmTree checkpoint but **not** the dataset it trains on.
It also needs a CUDA GPU and contains a 32-bit/64-bit disassembly mismatch. This package fixes those
problems and adds baselines and generalization experiments.

## What's here

```
demo.py              <- LIVE DEMO: compile → strip → recover functions → score
demo.ipynb           <- presentation walkthrough (runs in ~1 min, no training)
demo/sample.c        <- demo program with the tricky cases (no-return fn, jump table, ...)
train.py             <- train / evaluate one model (CLI)
experiments.py       <- our whole-binary tagger experiments (E1–E6 here = report's E1–E4 + extras)
repo_replication.py  <- the handbook's OWN model, run as released + fixes (report's B1–B4, ~90 min on CPU)
report/  <- LaTeX source of the IEEE report (compile with the IEEEtran class, e.g. on Overleaf)
make_figures.py      <- figures (PNG + PDF, IEEE column widths) and tables (Markdown + LaTeX)
scripts/build_dataset.py   compile 237 C programs × {gcc, clang} × {O0..O3} (parson fails to build, dropped)
scripts/preprocess.py      ELF → .text bytes, ground-truth labels, disassembly
scripts/make_notebook.py   regenerates demo.ipynb
src/elfdata.py       ELF parsing (pyelftools), linear-sweep disassembly (capstone), PalmTree normalization
src/palmtree_embed.py  pretrained PalmTree transformer + embedding cache
src/models.py        Byte Bi-RNN (Shin et al.), Opcode BiLSTM, PalmTree + BiLSTM
src/baselines.py     heuristic rules + gradient-boosted trees
src/data.py, src/metrics.py
palmtree/            pretrained PalmTree checkpoint + vocab (from the handbook repo)
checkpoints/         our trained models (palmtree.pt, opcode.pt, byte.pt)
data/bin/            compiled binaries (unstripped; demo strips them itself)
data/processed/      preprocessed samples  -- regenerate with `python scripts/preprocess.py` (8 s)
data/palmtree_cache.npz  PalmTree vectors of every unique instruction -- built automatically on first use
results/figures/     fig1 … fig10 (PNG + PDF)
results/tables/      Markdown + LaTeX tables, dataset stats
results/raw/         raw JSON for every experiment;  results/experiments.log = full training log
```

## Setup (Linux, macOS, or WSL; Python 3.9+; CPU is fine)

```bash
pip install -r requirements.txt
python scripts/preprocess.py        # rebuilds data/processed/ from data/bin/ (~10 s)
```
The first run that needs PalmTree embeddings (notebook, `train.py --model palmtree`) embeds and caches the
115,872 unique instructions once (~3 min on a laptop CPU). `demo.py` only embeds the instructions of the binary
it analyzes, so it is fast even without the cache.
`bert-pytorch` provides the class definitions the PalmTree checkpoint was pickled with.
Compiling `demo/sample.c` live needs `gcc` (or `clang`) and `strip`, which come standard on Linux/WSL.
On macOS, run the demo on one of the prebuilt ELF binaries in `data/bin/` instead (macOS compilers emit Mach-O, not ELF).

## Running the demo (presentation)

```bash
python demo.py demo/sample.c                    # gcc -O2, PalmTree + BiLSTM
python demo.py demo/sample.c --model all        # heuristic vs byte RNN vs opcode vs PalmTree
python demo.py demo/sample.c --cc clang --opt O3 --listing
python demo.py data/bin/gcc_O2/chibicc --model all      # a real test-set program (a C compiler!)
```
What it shows, step by step:
1. Compile the program, then **strip** it (`nm` reports "no symbols").
2. Extract `.text`, disassemble it, and normalize instructions into PalmTree tokens.
3. Predict a P(function start) for every instruction.
4. List the recovered functions (address, confidence, first instructions) and score them against the
   symbol table of the *unstripped* original (TP / FP / missed).

Or open `demo.ipynb` in Jupyter / VS Code and run all cells.

## Reproducing everything from scratch

```bash
# 1. sources (all from GitHub)
mkdir -p ../src && cd ../src
for r in TheAlgorithms/C lua/lua madler/zlib DaveGamble/cJSON antirez/kilo kokke/tiny-AES-c \
         antirez/sds rui314/chibicc lz4/lz4 kgabis/parson benhoyt/inih; do
  git clone --depth 1 https://github.com/$r.git $(echo $r | tr / _); done
cd -
# 2. build + preprocess (~2 min)
python scripts/build_dataset.py --src ../src --out data/bin
python scripts/preprocess.py
# 3. experiments (~75 min on a 2-core CPU; a few minutes on a GPU box) and figures
python experiments.py
python make_figures.py
python scripts/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace demo.ipynb
```
Train a single model: `python train.py --model palmtree` (≈3 min on CPU).

## Method in one paragraph

Each binary's `.text` section is linearly disassembled (capstone, x86-64). The disassembly recovers
100% of true function starts on instruction boundaries for this gcc/clang data. Every instruction is
normalized to PalmTree's token format (e.g. `mov qword ptr [rbp - 8], rax` → `mov qword [ rbp - 0x8 ] rax`;
branch targets and RIP-relative operands → `address`) and embedded with the frozen, pretrained PalmTree
transformer (mean-pooled hidden states, 128-d). A 2-layer bidirectional LSTM tags each instruction as
function-start or not. The loss is a weighted cross-entropy (positive class ×5), and the decision
threshold is tuned on validation data. The same tagger is also trained on two other embeddings from
handbook Sec. 2.3.3.1, raw one-hot bytes (Shin et al. 2015) and learned opcode embeddings, and compared
with two non-DL baselines.

## Experiment numbering (code vs. report)

The code numbers the experiments differently from the report:

| Code (`experiments.py`) | Report |
|---|---|
| E1 main comparison | E1 |
| E2 cross-optimization | E2 |
| E3 cross-compiler | E3 |
| E4 handbook sampling vs. whole-binary evaluation | extra, not in report (fig7) |
| E5 Intel CET | E4 |
| E6 error analysis + speed | Section VIII-E |
| `repo_replication.py` | B1–B4 |

## Changes vs. the handbook repo

| Handbook repo | This package | Why |
|---|---|---|
| no dataset (`Data/x86_O1/*.bb` missing) | builds one: 237 programs × 8 configs, split by program | needed to run anything |
| `binary_structure.py` disassembles in **32-bit** mode | 64-bit (`CS_MODE_64`) | PalmTree vocab is x86-64 (`rax`, `qword` …) |
| windows = end + start of the **same** function, 1 boundary at pos 5–15 | sliding windows over whole `.text`, real neighbours | synthetic windows overstate accuracy (report B4) |
| mean-pools PalmTree states incl. padding | masked mean over real tokens | cleaner embedding |
| CUDA only, re-encodes every instruction every batch | CPU/GPU, embeddings cached per unique instruction | ~100× faster on a laptop |
| CRT start-up stubs counted | CRT stubs masked out | they are identical in every binary (free points) |
| gcc default adds `endbr64` (CET) | `-fcf-protection=none` for main data; CET studied separately (report E4) | CET makes boundaries trivial |
