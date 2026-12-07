
**Byte Bi-RNN (Shin)** (rows = train, cols = test, F1)

| train \ test | gcc_O0 | gcc_O1 | gcc_O2 | gcc_O3 |
|---|---|---|---|---|
| gcc_O0 | 0.997 | 0.017 | 0.000 | 0.000 |
| gcc_O1 | 0.262 | 0.688 | 0.034 | 0.030 |
| gcc_O2 | 0.033 | 0.093 | 0.670 | 0.666 |
| gcc_O3 | 0.077 | 0.252 | 0.731 | 0.733 |

**Opcode BiLSTM** (rows = train, cols = test, F1)

| train \ test | gcc_O0 | gcc_O1 | gcc_O2 | gcc_O3 |
|---|---|---|---|---|
| gcc_O0 | 0.989 | 0.340 | 0.325 | 0.311 |
| gcc_O1 | 0.987 | 0.928 | 0.701 | 0.700 |
| gcc_O2 | 0.983 | 0.773 | 0.864 | 0.879 |
| gcc_O3 | 0.789 | 0.770 | 0.872 | 0.881 |

**PalmTree + BiLSTM** (rows = train, cols = test, F1)

| train \ test | gcc_O0 | gcc_O1 | gcc_O2 | gcc_O3 |
|---|---|---|---|---|
| gcc_O0 | 1.000 | 0.287 | 0.190 | 0.153 |
| gcc_O1 | 0.901 | 0.941 | 0.294 | 0.296 |
| gcc_O2 | 0.874 | 0.896 | 0.911 | 0.901 |
| gcc_O3 | 0.932 | 0.900 | 0.890 | 0.885 |
