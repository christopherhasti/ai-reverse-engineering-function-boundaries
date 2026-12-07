"""
MODEL ARCHITECTURES (handbook Sec. 2.4).

All three deep models are sequence taggers: read a sequence, emit a
"function starts here?" probability for every position.  They differ only in
how a position is embedded - mirroring the three embedding families in
handbook Sec. 2.3.3.1:

  ByteBiRNN       raw-byte one-hot encoding           (Shin et al., USENIX Sec'15)
  OpcodeBiLSTM    encoding of disassembled instructions (learned mnemonic+operand-kind embedding)
  PalmTreeBiLSTM  pre-trained instruction embedding    (PalmTree, CCS'21; the handbook repo's design)
"""
import torch
import torch.nn as nn


class ByteBiRNN(nn.Module):
    """One-hot byte -> 2-layer bidirectional GRU -> per-byte 2-way classifier."""

    def __init__(self, hidden=48, layers=2, dropout=0.1):
        super().__init__()
        self.onehot = nn.Embedding(256, 256)
        self.onehot.weight.data = torch.eye(256)
        self.onehot.weight.requires_grad = False
        self.rnn = nn.GRU(256, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                       # x: (B, T) uint8 as long
        h, _ = self.rnn(self.onehot(x))
        return self.out(h)                      # (B, T, 2)


class OpcodeBiLSTM(nn.Module):
    """Instruction = learned embedding(mnemonic) + embedding(operand pattern) -> BiLSTM."""

    def __init__(self, n_mnem, n_ops, dim=64, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.mnem = nn.Embedding(n_mnem, dim)
        self.ops = nn.Embedding(n_ops, dim)
        self.rnn = nn.LSTM(dim, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                       # x: (B, T, 2) long [mnemonic id, operand-pattern id]
        e = self.mnem(x[..., 0]) + self.ops(x[..., 1])
        h, _ = self.rnn(e)
        return self.out(h)


class PalmTreeBiLSTM(nn.Module):
    """Frozen PalmTree embedding (128-d, precomputed) -> BiLSTM -> classifier (handbook Fig. 2.4 / Code 2.5)."""

    def __init__(self, in_dim=128, hidden=64, layers=2, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.rnn = nn.LSTM(in_dim, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                       # x: (B, T, 128) float
        h, _ = self.rnn(self.norm(x))
        return self.out(h)


def build(kind, **kw):
    return {"byte": ByteBiRNN, "opcode": OpcodeBiLSTM, "palmtree": PalmTreeBiLSTM}[kind](**kw)
