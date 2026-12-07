| Approach | gcc -O2 F1 | gcc -O2 + CET F1 |
|---|---|---|
| endbr64-only rule | 0.002 | 0.820 |
| Heuristic rules | 0.387 | 0.399 |
| Gradient-boosted trees | 0.818 | 0.856 |
| Byte Bi-RNN (Shin) | 0.889 | 0.940 |
| Opcode BiLSTM | 0.931 | 0.913 |
| PalmTree + BiLSTM | 0.938 | 0.834 |
| Heuristic without endbr64 rule | 0.387 | 0.390 |
