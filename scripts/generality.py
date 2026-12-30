"""Do the paper's findings survive outside the cases they were found in? Writes results/generality.json.

    python scripts/generality.py            # every check, one process per core
"""
import json
import random
import sys

import chess
import numpy as np

from quantumchess import study as st
from quantumchess.arena import MinimaxPlayer, RandomPlayer, play
from quantumchess.brain import QuantumBrain
from quantumchess.devices import open_device
from quantumchess.features import feature_matrix
from quantumchess.kernels import AmplitudeKernel, Slate, _gray_transform
from quantumchess.rules_oracle import geometric_moves, make_move, rules_oracle
from quantumchess.value_net import load_value_net

SHARPNESS = 4.0


def slates_of(board, seed, n=3):
    """The first-round slates a player would build for this position, with exact scores."""
    table, domain = rules_oracle().truth_table(board), geometric_moves(board)
    legal = [p for p in domain if table[p]]
    score = dict(zip(legal, load_value_net().exact(feature_matrix(board, [make_move(board, *p) for p in legal]))))
    field = [domain[i] for i in np.random.default_rng(seed).permutation(len(domain))]
    return [Slate(c := field[i:i + 2 ** n], np.array([SHARPNESS * score[p] if p in score else -np.inf for p in c]))
            for i in range(0, len(field), 2 ** n)]


def scaling(cfg):
    """P(good) for M good of 2^n, random good sets, three Heron generations."""
    dev = open_device(st.device_spec(1, cfg["snapshot"]), seed=cfg["n"])
    kernel, rng = AmplitudeKernel(n=cfg["n"], iterations=cfg["k"]), np.random.default_rng(cfg["n"])
    per_set = []
    for _ in range(6):
        logits = np.full(kernel.size, -np.inf)
        logits[rng.permutation(kernel.size)[: cfg["M"]]] = 0
        s = Slate(list(range(kernel.size)), logits)
        got = kernel.decode(dev.run(kernel.jobs([s]), 2000)[0][0], s)
        per_set.append(np.isfinite(logits[got]).sum() / 2000)
    a = cfg["M"] / kernel.size
    return {**cfg, "p_good": float(np.mean(per_set)), "min": min(per_set), "max": max(per_set), "incoherent": a,
            "ideal": float(np.sin((2 * cfg["k"] + 1) * np.arcsin(a ** .5)) ** 2)}


def size(cfg):
    """What a bigger circuit costs: half of the slots illegal, so pure noise would give 50% illegal answers."""
    dev, N = open_device("noisy:1", seed=1), 2 ** cfg["n"]
    kernel = AmplitudeKernel(n=cfg["n"], iterations=cfg["k"])
    s = Slate(list(range(N)), np.where(np.arange(N) < N // 2, 0., -np.inf) - np.arange(N) % 5 * .5)
    job, = kernel.jobs([s])
    got, p, c = kernel.decode(dev.run([job], 20000)[0][0], s), kernel.probabilities(s), dev.cost(*job[:2])
    return {**cfg, "slots": N, "qubits": cfg["n"] + 1, "cz": c.cz, "fidelity": c.est_fidelity,
            "illegal": float(np.isinf(s.logits[got]).mean()),
            "policy_error": float(abs(np.bincount(got, minlength=N) / len(got) - p / p.sum()).sum() / 2)}


def real_slates(cfg):
    """Does amplification help on slates from real positions? Compare k = 0, the player's choice, and always 1."""
    dev = open_device(st.device_spec(cfg["noise"]), seed=1)
    kernel = AmplitudeKernel(n=3, iterations=cfg["k"], cz_error=dev.cz_error)
    acc = bad = shots = 0
    tv = []
    for i, item in enumerate(st.suite()):
        for s in slates_of(chess.Board(item["fen"]), i)[:4]:
            p = kernel.probabilities(s)
            if p.sum() == 0:
                continue
            got = kernel.decode(dev.run(kernel.jobs([s]), 1000)[0][0], s)
            acc, shots, bad = acc + len(got), shots + 1000, bad + int(np.isinf(s.logits[got]).sum())
            tv.append(abs(np.bincount(got, minlength=8) / max(len(got), 1) - p / p.sum()).sum() / 2)
    return {**cfg, "acceptance": acc / shots, "illegal_per_accepted": bad / acc, "policy_error": float(np.mean(tv)), "slates": len(tv)}


def play_ablation(cfg):
    """The amplitude player with amplification switched off, on the paired positions."""
    brain = QuantumBrain(open_device(st.device_spec(cfg["noise"]), seed=cfg["seed"]), "amplitude", seed=cfg["seed"])
    if cfg["k"] == "off":
        brain._kernel.max_iterations = 0
    out = []
    for item in st.suite():
        board, cp = chess.Board(item["fen"]), item["cp"]
        ans = next(iter(brain.propose(brain.think(board))), None)
        uci = chess.square_name(ans[0]) + chess.square_name(ans[1]) if ans else ""
        v = next((v for m, v in cp.items() if m[:4] == uci), None)
        out.append(None if v is None else float(st.win_prob(max(cp.values())) - st.win_prob(v)))
    return {**cfg, "win_loss": out}


def shuffles(cfg):
    """The four-move example over 200 random slot assignments instead of one."""
    e = json.load(open("results/evolution.json"))["plies"][cfg["ply"]]
    board, uci = chess.Board(e["before"]), e["uci"]
    want, flat, ks, legal = (chess.parse_square(uci[:2]), chess.parse_square(uci[2:4])), 0, 0, []
    kernel = AmplitudeKernel(n=3, cz_error=open_device("noisy:1").cz_error)
    for seed in range(200):
        s = next(s for s in slates_of(board, seed) if want in s.entries)
        ang = _gray_transform(3) @ (2 * np.arcsin(np.sqrt(kernel.probabilities(s))))
        flat += bool(np.ptp(np.abs(ang)) < 0.05)
        ks += kernel.choose_iterations(s) > 0
        legal.append(int(np.isfinite(s.logits).sum()))
    return {**cfg, "san": e["san"], "one_sided": flat / 200, "amplified": ks / 200, "mean_legal_in_slate": float(np.mean(legal))}


def angle_information(cfg):
    """Does the evenness of a circuit's angles tell how one-sided the position is, or just the slate?"""
    kernel, x, y, z = AmplitudeKernel(n=3), [], [], []
    for item in st.suite():
        board = chess.Board(item["fen"])
        for seed in range(4):
            sl = [s for s in slates_of(board, seed) if np.isfinite(s.logits).any()]
            q = np.exp(np.concatenate([s.logits[np.isfinite(s.logits)] for s in sl]))
            for s in sl:
                p = kernel.probabilities(s)
                a = np.abs(_gray_transform(3) @ (2 * np.arcsin(np.sqrt(p))))
                x.append(a.std()); y.append(q.max() / q.sum()); z.append(p.max() / p.sum())
    rank = lambda v: np.argsort(np.argsort(v))
    return {**cfg, "rank_corr_with_position": float(np.corrcoef(rank(x), rank(y))[0, 1]),
            "rank_corr_with_slate": float(np.corrcoef(rank(x), rank(z))[0, 1]), "slates": len(x)}


def dephased_graded(cfg):
    """Without coherence but with graded weights: acceptance can rise, but does the policy survive?"""
    rng, N, rows = np.random.default_rng(0), 8, []
    for _ in range(200):
        p = np.exp(-rng.exponential(1.5, N))
        p[rng.permutation(N)[:4]] = 0
        p /= p.max()
        psi = np.concatenate([np.sqrt(1 - p), np.sqrt(p)]) / np.sqrt(N)
        T, r = (2 * np.outer(psi, psi) - np.eye(2 * N)) ** 2, psi ** 2
        for _ in range(2):
            r = T @ r
        c = r[N:] / r[N:].sum()
        rows.append((p.mean(), r[N:].sum(), abs(c - p / p.sum()).sum() / 2, c[p == 0].sum(), np.sin(5 * np.arcsin(p.mean() ** .5)) ** 2))
    a = np.array(rows).mean(0)
    return {**cfg, "k": 2, "acceptance_k0": a[0], "acceptance_dephased": a[1], "policy_error_dephased": a[2],
            "illegal_dephased": a[3], "acceptance_coherent": a[4]}


class Argmax:
    """Fully classical: the same trained scores, highest one played. No circuit is sampled."""
    name = "classical argmax"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def move(self, board):
        moves = sorted((m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)), key=str)
        return moves[int(np.argmax(load_value_net().exact(feature_matrix(board, moves))))]


def attribution(cfg):
    """Who earns the wins: the same opponents against the classical argmax and the coin-flip player."""
    board, seed = chess.Board(), cfg["seed"]
    for uci in st.OPENINGS[seed // 2 % 8].split():
        board.push_uci(uci)
    hero = Argmax(seed) if cfg["hero"] == "argmax" else QuantumBrain(open_device("coin", seed=seed), "duel422", seed=seed)
    foe = RandomPlayer(seed) if cfg["foe"] == "random" else MinimaxPlayer(int(cfg["foe"][-1]), seed)
    white = seed % 2 == 0
    g = play(hero if white else foe, foe if white else hero, start=board.fen(), max_plies=120, seed=seed)
    s = {"1-0": 1.0, "0-1": 0.0}.get(g.result, 0.5)
    return {**cfg, "score": s if white else 1 - s}


def code_gain(cfg):
    return st.kernel_cell(cfg)


def cell(job):
    return job[0], globals()[job[0]](job[1])


SNAPS = ("FakeTorino", "FakeMarrakesh", "FakePittsburgh")
JOBS = [("scaling", dict(snapshot=s, n=n, M=M, k=k)) for s in SNAPS for n in (2, 3, 4, 5) for M in (1, 2) for k in (1, 2, 3)]
JOBS += [("size", dict(n=n, k=k)) for n in (2, 3, 4, 5, 6) for k in (0, 1)]
JOBS += [("real_slates", dict(noise=x, k=k)) for x in (0.3, 1, 3) for k in (0, "auto", 1)]
JOBS += [("play_ablation", dict(noise=x, k=k, seed=s)) for x in (1, 3) for k in ("auto", "off") for s in range(4)]
JOBS += [("shuffles", dict(ply=i)) for i in range(4)] + [("angle_information", {}), ("dephased_graded", {})]
JOBS += [("attribution", dict(hero=h, foe=f, seed=s)) for h in ("argmax", "coin") for f in ("random", "minimax1", "minimax2") for s in range(24)]
JOBS += [("code_gain", dict(kernel=k, noise=1, snapshot=s, seed=i, shots=20000)) for k in ("duel", "duel422") for s in SNAPS for i in range(3)]

if __name__ == "__main__":
    only = sys.argv[1:]                       # e.g. "size": refresh one check, keep the others
    out = {}
    if only:
        with open("results/generality.json") as fh:
            out = {k: v for k, v in json.load(fh)["data"].items() if k not in only}
        JOBS = [j for j in JOBS if j[0] in only]
    done = st.run_parallel(cell, JOBS, progress=lambda i, n: print(f"  {i}/{n}", flush=True) if i % 20 == 0 or i == n else None)
    for name, r in done:
        out.setdefault(name, []).append(r)
    with open("results/generality.json", "w") as fh:
        json.dump({"section": "generality", "provenance": st.provenance(), "data": out}, fh, indent=1)
