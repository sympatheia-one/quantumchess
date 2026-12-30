"""Does coherence help the player? A comparison with equal tuning, fixed before it was run.

    python scripts/shogi_coherence.py tune MODEL --part 0/4        # the grid, seeds 20 and 21
    python scripts/shogi_coherence.py confirm MODEL --part 0/4     # best setting of the grid, seeds 30 to 37
    python scripts/shogi_coherence.py report

PLAN. Four models share the table of 2021 rows, the 64 scores, the self-play and the optimiser.
  circuit   the six-qubit circuit
  layer     every qubit dephased after every layer; the laptop has added up the pieces (kind -1)
  piece     every qubit dephased after every piece; the pieces are added in the memory (kind -2)
  bits      six classical bits, each updated by every piece in any way a bit can be updated (kind -3)
Tuning: learning rate 0.001, 0.002, 0.004, 0.008, 0.016; 1 or 3 layers; starting angles within 0.05 or 0.3. Every model gets all
20 settings with two seeds, 640,000 positions, and is judged by its share of the points against the two-ply search in
800 games. The setting with the best mean goes on. Confirmation: eight new seeds, 2,000 games each. The hypothesis
"coherence helps" is supported against a model if the mean of the circuit is higher and a two-sided permutation test
on the eight against eight scores gives p < 0.05. Whatever comes out is reported. The three-run comparison of the
paper (circuit 40%, layer 52%, one untuned setting) is what this replaces.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from quantumshogi import selfplay as sp

OUT = Path(__file__).resolve().parents[1] / "results/shogi_coherence.jsonl"
KINDS = dict(circuit=0, layer=-1, piece=-2, bits=-3)
GRID = list(itertools.product((0.001, 0.002, 0.004, 0.008, 0.016), (1, 3), (0.05, 0.3)))


def run(model, seed, lr, layers, spread, games, positions=640_000, stage="tune"):
    learner = sp.Learner(seed, kind=KINDS[model], layers=layers, spread=spread)
    rounds = positions // 12800
    for i in range(rounds):
        learner.collect(100)
        loss = learner.fit(400, lr=sp.rate(i / rounds, lr))
    me = (100, sp.player(learner.net(), kind=KINDS[model]))
    score = {str(d): float(sp.matches(me, (d, sp.player()), games, seed=4000 + seed)[0].mean()) for d in ((2,) if stage == "tune" else (2, 3))}
    row = dict(stage=stage, model=model, seed=seed, lr=lr, layers=layers, spread=spread, positions=positions, loss=loss, score=score["2"], score3=score.get("3"))
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)
    return learner


def rows(stage, model):
    return [r for r in map(json.loads, OUT.read_text().splitlines()) if (r["stage"], r["model"]) == (stage, model)] if OUT.exists() else []


def best(model):
    table = {g: [r["score"] for r in rows("tune", model) if (r["lr"], r["layers"], r["spread"]) == g] for g in GRID}
    assert all(len(x) == 2 for x in table.values()), f"the grid of {model} is not complete"
    return max(GRID, key=lambda g: np.mean(table[g])), table


def permutation(a, b):
    both, k, d = np.array([*a, *b]), len(a), abs(np.mean(a) - np.mean(b))
    diffs = [abs(both[list(i)].mean() - np.delete(both, list(i)).mean()) for i in itertools.combinations(range(len(both)), k)]
    return float(np.mean(np.array(diffs) >= d - 1e-12))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["tune", "confirm", "report"])
    ap.add_argument("model", nargs="?", choices=KINDS)
    ap.add_argument("--part", default="0/1")
    o = ap.parse_args()
    i, n = map(int, o.part.split("/"))
    if o.what == "tune":
        have = {(r["seed"], r["lr"], r["layers"], r["spread"]) for r in rows("tune", o.model)}
        for seed, g in list(itertools.product((20, 21), GRID))[i::n]:
            if (seed, *g) not in have:
                run(o.model, seed, *g, games=800)
    elif o.what == "confirm":
        have = {r["seed"] for r in rows("confirm", o.model)}
        for seed in range(30, 38)[i::n]:
            if seed not in have:
                run(o.model, seed, *best(o.model)[0], games=2000, stage="confirm")
    else:
        for m in KINDS:
            if len(rows("tune", m)) == 2 * len(GRID):
                g, t = best(m)
                print(m, "best", g, round(np.mean(t[g]), 3), "| old setting", round(np.mean(t[0.002, 3, 0.05]), 3))
                print("   ", {k: round(float(np.mean(v)), 3) for k, v in t.items()})
        done = {m: [r["score"] for r in rows("confirm", m)] for m in KINDS}
        for m, x in done.items():
            if len(x) == 8:
                print(f"{m:8s} {np.mean(x):.3f} sd {np.std(x, ddof=1):.3f}", np.round(sorted(x), 3), "" if m == "circuit" or len(done["circuit"]) < 8 else f"p = {permutation(done['circuit'], x):.4f}")
