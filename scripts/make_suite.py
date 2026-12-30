"""Freeze a benchmark suite from the held-out part of the dataset (never seen in training)."""
import json
import sys

import numpy as np

src, out, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = np.load(src)
ends = np.cumsum(d["sizes"])
held_out = range(int(0.85 * len(ends)), len(ends))
rng = np.random.default_rng(7)
suite = []
for i in rng.permutation(list(held_out)):
    s = slice(ends[i] - d["sizes"][i], ends[i])
    cp = dict(zip(d["moves"][s].tolist(), d["cp"][s].astype(int).tolist()))
    if abs(max(cp.values())) <= 400 and len(cp) >= 15:       # undecided, with a real choice
        suite.append({"fen": str(d["fens"][i]), "cp": cp})
    if len(suite) == count:
        break
with open(out, "w") as fh:
    json.dump({"source": "Stockfish 16 depth 8, held-out positions", "positions": suite}, fh)
print(len(suite), "positions")
