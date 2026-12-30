"""Regenerate every number in the paper. Sections are independent:

    python scripts/run_studies.py positions paired controls amplification kernels games opponents \
        interference generations baseline usage rematch
"""
import json
import sys
import time

import chess
import numpy as np

from quantumchess import study as st
from quantumchess.features import feature_matrix
from quantumchess.value_net import load_value_net


def positions():
    """Answer quality and legality on 48 held-out positions, 4 seeds each."""
    configs = [dict(kernel="amplitude", votes=1), dict(kernel="amplitude", votes=15),
               dict(kernel="amplitude", votes=1, evaluator="exact"),
               dict(kernel="duel", votes=1), dict(kernel="duel422", votes=1)]
    cells = [dict(c, noise=n, seed=s, evaluator=c.get("evaluator", "quantum"))
             for n in st.NOISE for c in configs for s in range(4)]
    return st.summarise(run(st.position_cell, cells), ("kernel", "votes", "evaluator", "noise"))


def games():
    """Noisy brain vs an ideal copy of itself, bare and error-detected: 16 games per level."""
    cells = [dict(kernel=k, noise=n, seed=s, opening=s // 2 % 8, foe="ideal")
             for k in ("amplitude", "duel422") for n in (0, 1, 10, 30) for s in range(16)]
    return run(st.game_cell, cells)


def rematch():
    """80 fresh games per noise level against an ideal copy: the 16 in `games` were too few to tell the levels apart."""
    cells = [dict(kernel="duel422", noise=n, seed=s, opening=s // 2 % 8, foe="ideal") for n in (0, 1, 10) for s in range(16, 96)]
    return run(st.game_cell, cells)


def opponents():
    """Error-detected brain at Heron noise vs classical players: 24 games per pairing."""
    cells = [dict(kernel="duel422", noise=1, seed=s, opening=s // 2 % 8, foe=f, max_plies=120)
             for f in ("random", "minimax1", "minimax2") for s in range(24)]
    return run(st.game_cell, cells)


def kernels():
    """Bare against [[4,2,2]]-encoded duel: error per accepted sample."""
    cells = [dict(kernel=k, noise=n, seed=s, shots=20000) for k in ("duel", "duel422", "duel422v")
             for n in (0.3, 1, 3, 10, 30, 100) for s in range(3)]
    return run(st.kernel_cell, cells)


def interference():
    """Amplification with and without coherence, n = 6, 2 good candidates of 64."""
    return [st.interference_cell(dict(n=6, good=2, seed=s, iterations=8, dephase=d))
            for d in (False, True) for s in range(5)]


def amplification():
    """P(the single good move) after k Grover iterations at device noise."""
    cells = [dict(n=n, k=k, noise=x, seed=0) for n in (3, 4) for x in (0, 1, 3, 10) for k in (0, 1, 2, 3)]
    return run(st.amplification_cell, cells)


def paired():
    """Ideal vs Heron noise on the same positions, 8 seeds; raw win-probability losses are kept so
    that differences can be paired and clustered by position."""
    cells = [dict(kernel=k, votes=1, noise=n, seed=s) for k in ("amplitude", "duel", "duel422")
             for n in (0, 1) for s in range(100, 108)]
    return [{"kernel": c["kernel"], "noise": c["noise"], "seed": c["seed"],
             "illegal": [r[1] for r in c["rows"]], "win_loss": [r[3] for r in c["rows"]]}
            for c in run(st.position_cell, cells)]


def controls():
    """The same pipeline fed with coin flips instead of a quantum device."""
    cells = [dict(kernel=k, votes=1, noise="coin", seed=s, repeats=4) for k in ("amplitude", "duel422") for s in range(4)]
    return st.summarise(run(st.position_cell, cells), ("kernel", "noise"))


def generations():
    """Same brain on calibration snapshots of the three Heron generations."""
    cells = [dict(kernel=k, votes=1, noise=1, seed=s, snapshot=snap) for k in ("amplitude", "duel422")
             for snap in ("FakeTorino", "FakeMarrakesh", "FakePittsburgh") for s in range(4)]
    return st.summarise(run(st.position_cell, cells), ("kernel", "snapshot"))


def baseline():
    """Reference points on the same suite: random legal mover and exact argmax of the scores."""
    rng, rnd, arg = np.random.default_rng(0), [], []
    for item in st.suite():
        cp = item["cp"]
        best, moves = max(cp.values()), list(cp)
        q = load_value_net().exact(feature_matrix(chess.Board(item["fen"]), [chess.Move.from_uci(m) for m in moves]))
        arg.append(min(best - cp[moves[int(q.argmax())]], 1000))
        rnd += [min(best - cp[m], 1000) for m in rng.choice(moves, 50)]
    return {"random_legal_cp_loss": float(np.mean(rnd)), "exact_argmax_cp_loss": float(np.mean(arg)),
            "random_blunder": float(np.mean(np.array(rnd) >= 200))}


def usage():
    """Share of the amplitude brain's circuits that use amplification, on the 48-position suite."""
    return run(st.usage_cell, [dict(kernel="amplitude", noise=n, seed=0) for n in (0, 0.3, 1, 3, 10)])


def run(fn, cells):
    t = time.time()
    def progress(i, n):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n}  {time.time() - t:.0f}s", flush=True)
    return st.run_parallel(fn, cells, progress=progress)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(name, flush=True)
        data = {"section": name, "description": globals()[name].__doc__.strip(),
                "provenance": st.provenance(), "data": globals()[name]()}
        with open(f"results/{name}.json", "w") as fh:
            json.dump(data, fh, indent=1)
