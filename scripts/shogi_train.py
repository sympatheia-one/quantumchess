"""Self-play training of the minishogi evaluator, and the control experiments.

    python scripts/shogi_train.py prime                     # the shipped ensemble; writes src/quantumshogi/data/primed_*.npz
    python scripts/shogi_train.py arm circuit --seed 1      # one run of the control study; appends to results/shogi_arms.jsonl

Set NUMBA_NUM_THREADS=1 to run several arms side by side. Results do not depend on the number of threads.
"""
import argparse
import json
import time
from pathlib import Path

from quantumshogi import selfplay as sp
from quantumshogi.net import DATA

ROOT = Path(__file__).resolve().parents[1]
ARMS = {                            # what one control changes; everything else is equal
    "circuit": {},
    "no CZ": dict(kind=1),
    "dephased": dict(kind=-1),
    "tanh layer": dict(kind=2),
    "linear": dict(kind=3),
    "coin labels": dict(targets=1),
    "coin device": dict(mode=2),
    "2 qubits": dict(n=2),
    "4 qubits": dict(n=4),
    "8 qubits": dict(n=8),
    "1 layer": dict(layers=1),
    "ensemble 2": dict(members=2),
    "ensemble 4": dict(members=4),
}
RIVALS = {"random": 0, "greedy": 1, "search 2": 2, "search 3": 3}


def strength(net, kind, games, seed=77, **device):
    me = (100, sp.player(net, kind=kind, **device))
    return {name: round(float(sp.matches(me, (who, sp.player()), games, seed=seed)[0].mean()), 4) for name, who in RIVALS.items()}


def train(positions, marks, seed, games=400, on_mark=None, targets=0, mode=0, kind=0, **shape):
    """Alternate self-play and fitting; at each mark (positions seen) report strength without any noise."""
    learner, log, t = sp.Learner(seed, kind=kind, **shape), [], time.time()
    per_round = len(learner.S) * 100
    rounds, marks = positions // per_round, sorted(marks)
    loss = None
    for i in range(rounds + 1):
        while marks and learner.seen >= marks[0]:
            net = learner.net()
            log.append(dict(positions=learner.seen, loss=loss, **strength(net, kind, games)))
            print(f"{time.time() - t:6.0f} s", log[-1], flush=True)
            if on_mark:
                on_mark(learner.seen, net)
            marks.pop(0)
        if i < rounds:
            learner.collect(100, targets=targets, mode=mode, shots=64 if mode == 2 else 0)
            loss = learner.fit(400, lr=sp.rate(i / rounds))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prime", "arm"])
    ap.add_argument("arm", nargs="?", choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--positions", type=int)
    o = ap.parse_args()
    if o.what == "arm":
        n = o.positions or 640_000
        log = train(n, [0, *(n // 16 * 2 ** k for k in range(5))], 100 + o.seed, **ARMS[o.arm])
        with open(ROOT / "results/shogi_arms.jsonl", "a") as f:
            f.write(json.dumps(dict(arm=o.arm, seed=o.seed, log=log)) + "\n")
    else:
        n = o.positions or 5_120_000
        DATA.mkdir(exist_ok=True)
        log = train(n, [0, *(n // 256 * 4 ** k for k in range(5))], o.seed, games=1000, members=4,
                    on_mark=lambda seen, net: net.save(DATA / f"primed_{seen:09d}.npz"))
        (ROOT / "results/shogi_priming.json").write_text(json.dumps(log, indent=1))
