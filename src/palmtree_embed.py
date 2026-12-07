"""
INSTRUCTION EMBEDDING with the pretrained PalmTree transformer (handbook Sec. 2.4.1).

PalmTree (Li et al., CCS'21) is a BERT-style model pre-trained on x86-64 assembly
with three tasks (masked LM, context-window prediction, def-use prediction).
Each instruction is a "sentence" of tokens; its embedding is the mean of the
transformer's hidden states.  The checkpoint + vocab ship with the handbook repo.

Differences from the handbook repo's eval_utils.UsableTransformer:
  * runs on CPU or GPU (repo hard-codes CUDA)
  * mean-pools over real tokens only (repo also averages the padding positions)
  * caches embeddings per unique instruction string (huge speed-up: ~98% of
    instructions in a binary are repeats)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import palmtree_vocab  # noqa: E402

sys.modules.setdefault("vocab", palmtree_vocab)   # the vocab pickle refers to module 'vocab'

MAX_TOK = 20


class PalmTree:
    def __init__(self, model_path=ROOT / "palmtree/transformer.ep19",
                 vocab_path=ROOT / "palmtree/vocab", device="cpu"):
        self.device = device
        self.vocab = palmtree_vocab.WordVocab.load_vocab(str(vocab_path))
        self.model = torch.load(str(model_path), map_location=device, weights_only=False)
        self.model.eval()

    def _tokenize(self, texts):
        seqs, segs = [], []
        for t in texts:
            s = [self.vocab.sos_index] + self.vocab.to_seq(t) + [self.vocab.eos_index]
            s = s[:MAX_TOK]
            seg = [1] * len(s)
            seqs.append(s + [0] * (MAX_TOK - len(s)))
            segs.append(seg + [0] * (MAX_TOK - len(seg)))
        return torch.LongTensor(seqs), torch.LongTensor(segs)

    @torch.no_grad()
    def encode(self, texts, batch_size=512):
        out = []
        for i in range(0, len(texts), batch_size):
            seq, seg = self._tokenize(texts[i:i + batch_size])
            seq, seg = seq.to(self.device), seg.to(self.device)
            h = self.model(seq, seg)                       # (B, T, 128)
            m = (seq > 0).unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 128), np.float32)

    def unk_rate(self, texts):
        toks = [w for t in texts for w in t.split()]
        unk = sum(self.vocab.stoi.get(w, self.vocab.unk_index) == self.vocab.unk_index for w in toks)
        return unk / max(len(toks), 1)


class EmbeddingCache:
    """str -> 128-d vector, persisted to disk."""

    def __init__(self, path=ROOT / "data/palmtree_cache.npz"):
        self.path = Path(path)
        self.index, self.vecs = {}, np.zeros((0, 128), np.float32)
        if self.path.exists():
            z = np.load(self.path, allow_pickle=True)
            self.index = {s: i for i, s in enumerate(z["keys"].tolist())}
            self.vecs = z["vecs"]
        self._pt = None

    def ensure(self, texts, verbose=False):
        new = sorted({t for t in texts if t not in self.index})
        if not new:
            return
        if self._pt is None:
            self._pt = PalmTree()
        if verbose:
            print(f"PalmTree: embedding {len(new)} new unique instructions ...", flush=True)
        v = self._pt.encode(new)
        base = len(self.vecs)
        self.vecs = np.concatenate([self.vecs, v.astype(np.float32)])
        for i, t in enumerate(new):
            self.index[t] = base + i

    def lookup(self, texts):
        self.ensure(texts)
        return self.vecs[[self.index[t] for t in texts]]

    def save(self):
        keys = np.empty(len(self.index), dtype=object)
        for s, i in self.index.items():
            keys[i] = s
        np.savez_compressed(self.path, keys=keys, vecs=self.vecs)
