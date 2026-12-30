"""When do the CZ gates help? A comparison suggested by P. Wang, K. Hymas and J. Q. Quach, arXiv:2603.10289, fixed before it was run.

    python scripts/shogi_wiring.py tune --part 0/4
    python scripts/shogi_wiring.py confirm --part 0/4
    python scripts/shogi_wiring.py report

They train a circuit to play Pong and find that entangling gates help a lot. We find no gain from them in minishogi. In their
circuit every input turns one qubit, so without entangling gates no qubit ever sees two inputs. In ours every piece turns every qubit.

PLAN. Two wirings, each with and without the CZ gates; everything else as in the player.
  all   every row of the table turns all six qubits, as in the player
  one   a square, or a kind of piece in hand, turns one qubit only: square s qubit s mod 6, the five kinds in our hand and the
        five in theirs qubits 0 to 9 mod 6. The constant row still turns all.
Tuning: learning rate 0.002, 0.004, 0.008; 1 or 3 layers; seeds 40, 41; 640,000 positions; 800 games against the two-ply search.
Confirmation at the best setting of each: seeds 50 to 57, 2,000 games. Hypotheses: (1) with wiring `one` the circuit with CZ gates
scores higher than without, (2) with wiring `all` it does not. Test: two-sided permutation test on eight against eight, p < 0.05.
Whatever comes out is reported. One difference to Pong stays: our 64 scores read all six qubits jointly, so even without CZ gates
the readout can combine qubits.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from quantumshogi import selfplay as sp
from quantumshogi.net import FEATURES
from shogi_coherence import permutation

OUT = Path(__file__).resolve().parents[1] / "results/shogi_wiring.jsonl"
MODELS = list(itertools.product(("all", "one"), ("cz", "none")))
GRID = list(itertools.product((0.002, 0.004, 0.008), (1, 3)))


def mask(layers):
    row = np.arange(FEATURES)
    qubit = np.where(row < 2000, row // 80, (row - 2000) // 2) % 6
    m = (np.arange(6 * (2 * layers + 1))[None] % 6 == qubit[:, None]).astype(np.float32)
    m[-1] = 1
    return m


def rows(**want):
    return [r for r in map(json.loads, OUT.read_text().splitlines()) if all(r[k] == v for k, v in want.items())] if OUT.exists() else []


def run(wiring, gates, seed, lr, layers, games, stage, positions=640_000):
    if rows(stage=stage, wiring=wiring, gates=gates, seed=seed, lr=lr, layers=layers):
        return
    kind = 0 if gates == "cz" else 1
    learner = sp.Learner(seed, kind=kind, layers=layers, mask=mask(layers) if wiring == "one" else None)
    rounds = positions // 12800
    for i in range(rounds):
        learner.collect(100)
        loss = learner.fit(400, lr=sp.rate(i / rounds, lr))
    score = float(sp.matches((100, sp.player(learner.net(), kind=kind)), (2, sp.player()), games, seed=4000 + seed)[0].mean())
    row = dict(stage=stage, wiring=wiring, gates=gates, seed=seed, lr=lr, layers=layers, loss=loss, score=score)
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def best(wiring, gates):
    got = {g: [r["score"] for r in rows(stage="tune", wiring=wiring, gates=gates, lr=g[0], layers=g[1])] for g in GRID}
    assert all(len(x) == 2 for x in got.values()), "the grid is not complete"
    return max(GRID, key=lambda g: np.mean(got[g]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["tune", "confirm", "report"])
    ap.add_argument("--part", default="0/1")
    o = ap.parse_args()
    i, k = map(int, o.part.split("/"))
    if o.what == "tune":
        for seed, g, m in list(itertools.product((40, 41), GRID, MODELS))[i::k]:
            run(*m, seed, *g, 800, "tune")
    elif o.what == "confirm":
        for j, (m, seed) in enumerate(itertools.product(MODELS, range(50, 58))):
            if j % k == i:
                run(*m, seed, *best(*m), 2000, "confirm")
    else:
        for w in ("all", "one"):
            x = {g: [r["score"] for r in rows(stage="confirm", wiring=w, gates=g)] for g in ("cz", "none")}
            for g, y in x.items():
                print(w, g, best(w, g), f"{np.mean(y):.3f} sd {np.std(y, ddof=1):.3f}", np.round(sorted(y), 3))
            print(w, "p =", permutation(x["cz"], x["none"]))
