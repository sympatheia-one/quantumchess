"""Qubits or bits as the memory of the board: the pieces stream by, n units are kept, then the move arrives as a question.

    python scripts/shogi_memory.py data                                  # positions and the teacher's value of every move
    python scripts/shogi_memory.py run qubits --n 6 --lr 0.004 --seed 0
    python scripts/shogi_memory.py tune --part 0/4; ... confirm --part 0/4   # the plan below
    python scripts/shogi_memory.py report

Both players see the board through the same circuit (RY RZ CZ, RY RZ CZ, RY; 5n angles, sums of table rows).
  qubits   the state is kept. The move turns it (RZ on every qubit, CZ on the line, RY) and it is measured.
  bits     the state is measured at the handover and n classical bits are kept.
Then a table that belongs to the move gives every bitstring a score in [-1, 1]; for the bits this table is the best anyone
can do with them, so nothing is lost by not turning them. Move and board meet nowhere else.
  bits+    as bits, with one layer more for the board: 7n angles, as many as qubits has in total for board and move.
  coins    as bits, but the bits are independent and each has one learned angle: n biased coins.

PLAN, fixed after trials with seed 0 (rows with stage "try"; one or two qubits did better than as many bits, six did
not clearly) and before any other run. n = 1, 2, 3, 4, 6. Learning rates 0.002, 0.004, 0.008, 0.016 for every model and
n, two seeds each (1, 2), 8,000 steps; the rate with the smallest error goes on. Verdict: eight new seeds (10 to 17),
20,000 steps, positions that were not trained on. Main measure: the root mean square error of the value of a move.
Second: how often the chosen move is the teacher's. "Qubits remember more than bits" is supported at a given n if qubits beat the best
of the three classical models with p < 0.01 in a permutation test (0.05 divided by the five sizes).

GAMES, planned before the verdict was known. A smaller error need not win games. For every n the eight qubit memories
of the verdict meet the eight memories of the best classical model, seed by seed, in 1,000 games each. "Coherence
helps to play" is supported at a given n if the mean score is above one half with p < 0.01 when the signs of the eight
differences are flipped at random. For the scale, both also play 1,000 games against the greedy player.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from quantumshogi import selfplay as sp
from quantumshogi.net import FEATURES, primed
from quantumshogi.selfplay import START

ROOT = Path(__file__).resolve().parents[1]
OUT, MOVES = ROOT / "results/shogi_memory.jsonl", 2048
DEEP = {"qubits": 2, "bits": 2, "bits+": 3, "coins": 0}
SIZES, RATES = (1, 2, 3, 4, 6), (0.002, 0.004, 0.008, 0.016)
jit, pjit = njit(cache=True, fastmath=True), njit(cache=True, parallel=True, fastmath=True)


@jit
def mirrored(s):
    """The rule of `features`: is this board looked at in the mirror?"""
    kf, ef = sp.where(s, 6) % 5, sp.where(s, 16) % 5
    return kf > 2 or (kf == 2 and ef > 2)


@jit
def question(frm, to, promote, flip):
    if flip:
        frm, to = frm // 5 * 5 + 4 - frm % 5 if frm < 25 else frm, to // 5 * 5 + 4 - to % 5
    return frm + 32 * to + 1024 * promote


@pjit
def label(S, W, c, rows, moves, q, count):
    """The teacher's value of every legal move, with mates and nothing else from the rules."""
    for i in prange(len(S)):
        out, tmp = np.empty((256, 3), np.int64), np.empty(32, np.int64)
        m = min(sp.legal(S[i].copy(), out), moves.shape[1])
        sp.features(S[i], tmp)
        rows[i], count[i], flip = tmp[:sp.ACTIVE], m, mirrored(S[i])
        boards = np.empty((m, S.shape[1]), S.dtype)
        for j in range(m):
            boards[j] = sp.step(S[i].copy(), out[j, 0], out[j, 1], out[j, 2])
            moves[i, j] = question(out[j, 0], out[j, 1], out[j, 2], flip)
        v = -sp.evaluate(boards, W, c, 6, 3, 0, 0, 0, sp.IDEAL, np.zeros(4, np.uint64))
        for j in range(m):
            q[i, j] = v[j] if sp.can_answer(boards[j]) else 1.0


@pjit
def value(rows, moves, W, U, C, n, deep, qubits, v, err, y, gw, gu, gc, grad):
    """Values of (board, move) pairs; with grad also the gradients of err^2 / batch by angles and scores."""
    D, k = 1 << n, n * (2 * deep + 1)
    for g in prange((len(rows) + 31) // 32):
        lo, hi = 32 * g, min(len(rows), 32 * g + 32)
        B = hi - lo
        a, c = np.zeros((k + 2 * n, B)), np.empty((D, B))
        for b in range(B):
            for f in rows[lo + b]:
                for j in range(k):
                    a[j, b] += W[f, j]
            if qubits:
                a[k:, b] = U[moves[lo + b]]
            for i in range(D):
                c[i, b] = np.tanh(C[moves[lo + b], i])
        layers = deep + qubits
        A = a[:n * (2 * layers + 1)]
        re, im = np.empty((D, B)), np.empty((D, B))
        sp.run(A, n, layers, 0, re, im)
        p = re ** 2 + im ** 2
        x = np.zeros(B)
        for i in range(D):
            x += c[i] * p[i]
        v[lo:hi] = x
        if not grad:
            continue
        err[lo:hi] = x - y[lo:hi]
        f = 2 * err[lo:hi] / len(rows)
        da = np.zeros(a.shape)
        lr, li = c * re, c * im
        pr, pi, z = np.empty((D, B)), np.empty((D, B)), np.empty((D, B))
        for l in range(layers, -1, -1):
            if l < layers:
                h = 2 * n * l + n
                z = lr * im - li * re
                for i in range(D):
                    for q in range(n):
                        da[h + q] += (1.0 - 2.0 * (i >> q & 1)) * z[i]
                sp.phases(A[h:h + n], 0, pr, pi)
                sp.turn(re, im, pr, pi, -1.0)
                sp.turn(lr, li, pr, pi, -1.0)
            for q in range(n):
                h, w = 2 * n * l + q, 1 << q
                for i in range(D):
                    if not i & w:
                        da[h] += lr[i + w] * re[i] + li[i + w] * im[i] - lr[i] * re[i + w] - li[i] * im[i + w]
                sp.ry_all(re, im, q, A[h], -1.0)
                sp.ry_all(lr, li, q, A[h], -1.0)
        for b in range(B):
            gw[lo + b] = f[b] * da[:k, b]
            gu[lo + b] = f[b] * da[k:, b]
            for i in range(D):
                gc[lo + b, i] = f[b] * p[i, b] * (1 - c[i, b] ** 2)


@jit
def adam(w, touched, g, m, v, lr, t):
    """Adam on the rows of a table that were used (a row that was not used keeps its moments)."""
    c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    for r in range(len(w)):
        if touched[r]:
            for k in range(w.shape[1]):
                m[r, k] = 0.9 * m[r, k] + 0.1 * g[r, k]
                v[r, k] = 0.999 * v[r, k] + 0.001 * g[r, k] ** 2
                w[r, k] -= lr * (m[r, k] / c1) / (np.sqrt(v[r, k] / c2) + 1e-6)


@jit
def scatter(G, touched, rows, d):
    G[:], touched[:] = 0, False
    for i in range(len(rows)):
        for f in rows[i]:
            touched[f] = True
            G[f] += d[i]


@jit
def choose(s, keys, checks, ply, out, m, tables, n, deep, qubits, r):
    """The move with the highest value; mates and repetitions come from the rules, as for the other players."""
    rows, moves, tmp, flip = np.empty((m, sp.ACTIVE), np.int64), np.empty(m, np.int64), np.empty(32, np.int64), mirrored(s)
    sp.features(s, tmp)
    for i in range(m):
        rows[i], moves[i] = tmp[:sp.ACTIVE], question(out[i, 0], out[i, 1], out[i, 2], flip)
    v, none = np.empty(m), np.empty((0, 0))
    value(rows, moves, *tables, n, deep, qubits, v, v, v, none, none, none, False)
    best, choice = -1e9, 0
    for i in range(m):
        q = sp.step(s, out[i, 0], out[i, 1], out[i, 2])
        end = sp.repetition(keys, checks, ply, q)
        x = -1.0 * end if end != 2 else v[i] if sp.can_answer(q) else 1.0
        if x > best:
            best, choice = x, i
    return choice


@jit
def games(count, rng, open_rng, A, deepA, qubitsA, who, dummy, B, deepB, n, score):
    """A plays the greedy player (who = 1), a deeper search, or, if who is -1, the memory player B. Openings as in `sp.matches`."""
    for g in range(count):
        r, o = rng[g], open_rng[g // 2].copy()
        keys, checks, out = np.empty(160, np.uint64), np.zeros(160, np.bool_), np.empty((256, 3), np.int64)
        while True:
            s, ply, ok = START.copy(), 0, True
            keys[0] = sp.key(s)
            for _ in range(4):
                m = sp.legal(s, out)
                if m == 0:
                    ok = False
                    break
                i = int(sp.rand(o) * m)
                s = sp.step(s, out[i, 0], out[i, 1], out[i, 2])
                ply += 1
                keys[ply], checks[ply] = sp.key(s), sp.in_check(s)
            if ok and sp.legal(s, out) and abs(sp.search(s, 2, -1e9, 1e9)) < 3:
                break
        result = 0
        while ply < 150:
            m = sp.legal(s, out)
            if m == 0:
                result = -1 if s[35] == 0 else 1
                break
            if (s[35] == 0) == (g % 2 == 0):
                i = choose(s, keys, checks, ply, out, m, A, n, deepA, qubitsA, r)
            elif who < 0:
                i = choose(s, keys, checks, ply, out, m, B, n, deepB, False, r)
            else:
                i, _ = sp.pick(s, keys, checks, ply, out, m, who, *dummy, r)
            q = sp.step(s, out[i, 0], out[i, 1], out[i, 2])
            end = sp.repetition(keys, checks, ply, q)
            s, ply = q, ply + 1
            keys[ply], checks[ply] = sp.key(s), sp.in_check(s)
            if end != 2:
                result = end if s[35] == 0 else -end
                break
        score[g] = 0.5 + 0.5 * (result if g % 2 == 0 else -result)


def play(A, modelA, who, n, seed, B=None, modelB="bits", count=1000):
    score = np.empty(count)
    A, B = (tuple(np.ascontiguousarray(x, float) for x in (t or A)) for t in (A, B))
    games(count, sp.seeds(seed, count), sp.seeds(seed + 10 ** 6, count // 2 + 1), A, DEEP[modelA], modelA == "qubits", who, sp.player(), B, DEEP[modelB], n, score)
    return float(score.mean())


def data(path, positions=128_000, seed=9):
    """Positions of the shipped player at 15% random moves, each with the teacher's value of up to 96 moves."""
    L, net = sp.Learner(seed), primed()
    L.W, L.raw, L.kind = net.W, np.arctanh(np.clip(net.c, -.999999, .999999))[:, None], 0
    L.copies = np.zeros((net.members, len(L.y)))
    boards = []
    while sum(map(len, boards)) < positions:
        L.collect(3)                                        # keep one position in three plies
        boards.append(L.S.copy())
    S = np.concatenate(boards)[:positions]
    rows, moves, q, count = np.empty((positions, sp.ACTIVE), np.int64), np.zeros((positions, 96), np.int64), np.zeros((positions, 96)), np.empty(positions, np.int64)
    label(S, net.W, net.c, rows, moves, q, count)
    np.savez(path, rows=rows.astype(np.int16), moves=moves.astype(np.int16), q=q.astype(np.float32), count=count.astype(np.int16))


def train(model, d, n, lr, seed, steps=20_000, batch=256, test=16_000):
    rng, qubits, deep, D = np.random.default_rng(seed), model == "qubits", DEEP[model], 2 ** n
    W, U, C = rng.uniform(-.05, .05, (FEATURES, n * (2 * deep + 1))), rng.uniform(-.05, .05, (MOVES, 2 * n)), rng.uniform(-.5, .5, (MOVES, D))
    W[-1] *= 10
    tables = [W, U, C]
    moments = [(np.zeros_like(x), np.zeros_like(x)) for x in tables]
    G, touched = [np.empty_like(x) for x in tables], [np.empty(len(x), bool) for x in tables]
    g = [np.empty((batch, x.shape[1])) for x in tables]
    v, err, train_n = np.empty(batch), np.empty(batch), len(d["rows"]) - test
    for t in range(1, steps + 1):
        i = rng.integers(0, train_n, batch)
        j = (rng.random(batch) * d["count"][i]).astype(int)
        m = d["moves"][i, j].astype(np.int64)
        value(d["rows"][i].astype(np.int64), m, W, U, C, n, deep, qubits, v, err, d["q"][i, j].astype(float), *g, True)
        for k, r in enumerate((d["rows"][i].astype(np.int64), m[:, None], m[:, None])):
            if k == 1 and not qubits:
                continue
            scatter(G[k], touched[k], r, g[k])
            adam(tables[k], touched[k], G[k], *moments[k], sp.rate(t / steps, lr) * (1 if k == 0 else 3), t)
    return tables, judge(tables, d, n, deep, qubits, slice(train_n, None))


def judge(tables, d, n, deep, qubits, part):
    rows, moves, q, count = (d[k][part] for k in ("rows", "moves", "q", "count"))
    i = np.repeat(np.arange(len(count)), count)
    j = np.concatenate([np.arange(x) for x in count])
    y, v, e = q[i, j].astype(float), np.empty(len(i)), np.empty(0)
    none = np.empty((0, 0))
    value(rows[i].astype(np.int64), moves[i, j].astype(np.int64), *tables, n, deep, qubits, v, e, y, none, none, none, False)
    start = np.r_[0, np.cumsum(count)]
    same = lost = 0.0
    for a, b in zip(start, start[1:]):
        k = v[a:b].argmax()
        same += y[a + k] >= y[a:b].max() - 1e-9
        lost += y[a:b].max() - y[a + k]
    within = y - np.repeat(np.add.reduceat(y, start[:-1]) / count, count)               # how much a move differs from its rivals
    return dict(rms=float(np.sqrt(np.mean((v - y) ** 2))), r2=float(1 - np.mean((v - y) ** 2) / y.var()), move_spread=float(within.std()),
                same=same / len(count), lost=lost / len(count))


def done(stage, **want):
    rows = [json.loads(x) for x in OUT.read_text().splitlines()] if OUT.exists() else []
    return [r for r in rows if r["stage"] == stage and all(r[k] == v for k, v in want.items())]


def one(stage, model, d, n, lr, seed, steps):
    if done(stage, model=model, n=n, lr=lr, seed=seed, steps=steps):
        return
    t = time.time()
    row = dict(stage=stage, model=model, n=n, lr=lr, seed=seed, steps=steps, **train(model, d, n, lr, seed, steps)[1])
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, f"{time.time() - t:.0f} s", flush=True)


def best(model, n):
    got = {lr: [r["rms"] for r in done("tune", model=model, n=n, lr=lr)] for lr in RATES}
    assert all(len(x) == 2 for x in got.values()), (model, n, "not tuned")
    return min(RATES, key=lambda lr: np.mean(got[lr]))


def strongest(n):
    """The classical model with the smallest error in the verdict."""
    return min((m for m in DEEP if m != "qubits"), key=lambda m: np.mean([r["rms"] for r in done("confirm", model=m, n=n)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["data", "run", "tune", "confirm", "games", "report"])
    ap.add_argument("model", nargs="?", choices=DEEP)
    ap.add_argument("--file", default=str(ROOT / "runs/memory_data.npz"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--stage", default="try")
    ap.add_argument("--part", default="0/1")
    o = ap.parse_args()
    if o.what == "data":
        Path(o.file).parent.mkdir(exist_ok=True)
        data(o.file)
    elif o.what == "run":
        one(o.stage, o.model, dict(np.load(o.file)), o.n, o.lr, o.seed, o.steps)
    elif o.what in ("tune", "confirm"):
        i, k = map(int, o.part.split("/"))
        d = dict(np.load(o.file))
        for m, n in list(itertools.product(DEEP, SIZES))[i::k]:
            if o.what == "tune":
                for lr, seed in itertools.product(RATES, (1, 2)):
                    one("tune", m, d, n, lr, seed, 8_000)
            else:
                for seed in range(10, 18):
                    one("confirm", m, d, n, best(m, n), seed, 20_000)
    elif o.what == "games":
        i, k = map(int, o.part.split("/"))
        d = dict(np.load(o.file))
        for n, seed in list(itertools.product(SIZES, range(10, 18)))[i::k]:
            if done("games", n=n, seed=seed):
                continue
            rival = strongest(n)
            q, c = (train(m, d, n, best(m, n), seed, 20_000)[0] for m in ("qubits", rival))
            row = dict(stage="games", n=n, seed=seed, rival=rival, duel=play(q, "qubits", -1, n, 500 + seed, c, rival),
                       qubits_greedy=play(q, "qubits", 1, n, 600 + seed), rival_greedy=play(c, rival, 1, n, 600 + seed))
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(row, flush=True)
    else:
        from shogi_coherence import permutation
        for n in SIZES:
            got = {m: done("confirm", model=m, n=n) for m in DEEP}
            rival = strongest(n)
            for m, x in got.items():
                print(n, f"{m:7s} lr {x[0]['lr']}", *(f"{k} {np.mean([r[k] for r in x]):.4f} ({np.std([r[k] for r in x], ddof=1):.4f})" for k in ("rms", "same", "lost")), len(x))
            print("  best classical:", rival, *(f"p({k}) = {permutation([r[k] for r in got['qubits']], [r[k] for r in got[rival]]):.4f}" for k in ("rms", "same", "lost")))
            duels = np.array([[r[k] for k in ("duel", "qubits_greedy", "rival_greedy")] for r in done("games", n=n)])
            if len(duels) == 8:
                x = duels[:, 0] - .5
                flips = np.abs([np.mean(x * f) for f in itertools.product((1, -1), repeat=8)])
                print("  games: qubits", np.round(duels.mean(0), 3), f"p = {np.mean(flips >= abs(x.mean()) - 1e-12):.4f}", np.round(np.sort(duels[:, 0]), 3))
