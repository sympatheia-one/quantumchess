"""Looking ahead and learning without a teacher. Writes results/learning.json.

    python scripts/self_teach.py prepare train.npz cache.npz     # expand a two-move tree for each position
    python scripts/self_teach.py learn train.npz cache.npz

One 16-slot amplitude slate holds 4 own moves x 4 replies. Slot (m, r) is loaded with
    policy(m) * opponent_policy(r | m) * value(m, r),
so measuring the move register gives  P'(m) ~ policy(m) * E_reply[value]  (lookahead theorem), which is
never worse than the policy it started from (improvement theorem). The value network is then fitted to
the accepted samples, and the loop repeats. The only chess knowledge supplied is the rules and the piece
values at the leaves; Stockfish labels are used for grading held-out positions, never for training.
"""
import json
import sys
import time

import chess
import numpy as np

from quantumchess import study as st
from quantumchess.devices import open_device
from quantumchess.features import VALUE, _best_capture, feature_matrix
from quantumchess.kernels import AmplitudeKernel, Slate

LAMBDA = 6.0            # value = exp(LAMBDA * (win probability - 1))
ITER, BATCH, SHOTS, STEPS = 16, 240, 256, 12


def leaf(board, us):
    """Win probability from material alone, `us` to move, after our best safe capture."""
    cp = sum(VALUE[p.piece_type] * (1 if p.color == us else -1) for p in board.piece_map().values() if p.piece_type != chess.KING)
    return float(st.win_prob(cp + (_best_capture(board) if board.turn == us else 0)))


def expand(args):
    """All (move, reply) leaves of one position, plus the value of each move without looking further."""
    fen, moves = args
    board, us = chess.Board(fen), chess.Board(fen).turn
    out = []
    for uci in moves:
        after = board.copy(stack=4)
        after.push(chess.Move.from_uci(uci))
        cp = sum(VALUE[p.piece_type] * (1 if p.color == us else -1) for p in after.piece_map().values() if p.piece_type != chess.KING)
        replies = [m for m in after.legal_moves if m.promotion in (None, chess.QUEEN)]
        greedy = float(st.win_prob(cp))
        if not replies:
            u = 1.0 if after.is_check() else 0.5
            out.append((u, np.zeros((1, 6)), np.array([u])))
            continue
        values = []
        for r in replies:
            after.push(r)
            values.append(0.0 if after.is_checkmate() else 0.5 if after.is_stalemate() else leaf(after, us))
            after.pop()
        out.append((greedy, feature_matrix(after, replies), np.array(values)))
    return out


def prepare(src, dst, n_train=600, n_test=750):
    d = np.load(src)
    ends = np.cumsum(d["sizes"])
    cut = int(0.85 * len(ends))
    pick = np.r_[np.random.default_rng(3).permutation(cut)[:n_train], np.arange(cut, min(cut + n_test, len(ends)))]
    args = [(str(d["fens"][i]), d["moves"][ends[i] - d["sizes"][i]:ends[i]].tolist()) for i in pick]
    trees = st.run_parallel(expand, args)
    R = max(len(u) for t in trees for _, _, u in t)
    M = max(len(t) for t in trees)
    X, U = np.zeros((len(trees), M, R, 6), np.float32), np.full((len(trees), M, R), np.nan, np.float32)
    G = np.full((len(trees), M), np.nan, np.float32)
    for i, t in enumerate(trees):
        for j, (g, x, u) in enumerate(t):
            G[i, j], X[i, j, :len(u)], U[i, j, :len(u)] = g, x, u
    np.savez_compressed(dst, pick=pick, n_train=n_train, X=X, U=U, G=G)
    print(X.shape)


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def two_move_slate(logp, reply_scores, u, lookahead=True, greedy=None, sharp=4.0, lam=LAMBDA):
    """16 log-weights, 4 per move. Without lookahead the value is the material right after the move."""
    logits = np.full(16, -np.inf)
    for a in range(4):
        ok = np.flatnonzero(~np.isnan(u[a]))
        top = ok[np.argsort(-reply_scores[a][ok])[:4]]
        q = softmax(sharp * reply_scores[a][top])
        v = u[a][top] if lookahead else np.full(len(top), greedy[a])
        logits[4 * a:4 * a + len(top)] = logp[a] + np.log(q) + lam * (v - 1)
    return Slate(list(range(16)), logits)


def learn(cfg):
    import jax
    import jax.flatten_util
    import jax.numpy as jnp

    from train_value_net import load, models, regret
    X, C, M = load(cfg["src"])
    c = np.load(cfg["cache"])
    pick, nt = c["pick"][: int(c["n_train"])], int(c["n_train"])
    RX, U, G = c["X"][:nt], c["U"][:nt], c["G"][:nt]
    cut = int(0.85 * len(X))
    p, f, _ = models(np.random.default_rng(cfg["seed"]), 3)["qnn"]
    p["v"] = p["v"] * 0.0 + jnp.array(np.random.default_rng(cfg["seed"] + 99).normal(size=6) * 0.3)   # knows nothing
    flat, unravel = jax.flatten_util.ravel_pytree(p)
    grad = jax.jit(jax.grad(lambda z, x, t: -(t * jax.nn.log_softmax(f(unravel(z), x))).sum(1).mean()))
    score = jax.jit(lambda z, x: f(unravel(z), x))
    rng, dev = np.random.default_rng(cfg["seed"]), open_device(cfg["device"], seed=cfg["seed"])
    kernel = AmplitudeKernel(n=4, cz_error=getattr(dev, "cz_error", 0.0))
    m1 = m2 = jnp.zeros_like(flat)
    step, curve = 0, [regret(np.asarray(score(flat, X[cut:])), C[cut:], M[cut:])]
    for _ in range(ITER):
        rows = rng.permutation(nt)[:BATCH]
        moves = np.array([rng.permutation(np.flatnonzero(~np.isnan(G[i, :M.shape[1]])))[:4] for i in rows])
        x = X[pick[rows][:, None], moves]
        logp = np.log(softmax(np.asarray(score(flat, x))))
        rs = np.asarray(score(flat, RX[rows[:, None], moves]))
        slates = [two_move_slate(logp[b], rs[b], U[i][moves[b]], cfg["lookahead"], G[i][moves[b]]) for b, i in enumerate(rows)]
        T = np.zeros((BATCH, 4), np.float32)
        for b, bits in enumerate(dev.run(kernel.jobs(slates), SHOTS)):
            got = kernel.decode(bits[0], slates[b])
            T[b] = np.bincount(got // 4, minlength=4) / max(len(got), 1)
        for _ in range(STEPS):
            j, step = rng.permutation(BATCH)[:60], step + 1
            g = grad(flat, x[j], T[j])
            m1, m2 = 0.9 * m1 + 0.1 * g, 0.999 * m2 + 0.001 * g * g
            flat = flat - 0.03 * (m1 / (1 - 0.9 ** step)) / (jnp.sqrt(m2 / (1 - 0.999 ** step)) + 1e-8)
        curve.append(regret(np.asarray(score(flat, X[cut:])), C[cut:], M[cut:]))
    return {**{k: v for k, v in cfg.items() if k not in ("src", "cache")}, "win_loss": [r[0] for r in curve],
            "cp_loss": [r[1] for r in curve], "top_move": [r[2] for r in curve], "shots": dev.shots_used,
            "params": {k: np.asarray(v).tolist() for k, v in unravel(flat).items()}}


def lookahead_at_play(cfg):
    """The Stockfish-trained player, with and without a two-move slate for its final four candidates."""
    from quantumchess.value_net import load_value_net
    d, c, net = dict(np.load(cfg["src"])), dict(np.load(cfg["cache"])), load_value_net()   # decompress once
    ends, nt = np.cumsum(d["sizes"]), int(c["n_train"])
    dev = open_device(cfg["device"], seed=0)
    kernel = AmplitudeKernel(n=4, cz_error=getattr(dev, "cz_error", 0.0))
    span = range(0, 300) if cfg["split"] == "tune" else range(nt + 300, len(c["pick"]))       # the first 300 were seen in the pilot
    base, ahead = [], []
    for i in span:
        k = c["pick"][i]
        s = slice(ends[k] - d["sizes"][k], ends[k])
        cp, x = d["cp"][s], d["features"][s]
        if len(cp) < 4:
            continue
        sc = net.exact(x)
        four = np.argsort(-sc)[:4]
        rs = np.array([net.exact(c["X"][i, a]) for a in four])
        sl = two_move_slate(4 * sc[four], rs, c["U"][i][four], lam=cfg["lam"])
        got = kernel.decode(dev.run(kernel.jobs([sl]), 512)[0][0], sl)
        choice = four[np.bincount(got // 4, minlength=4).argmax()]
        w = st.win_prob(cp)
        base.append(w.max() - w[four[0]]); ahead.append(w.max() - w[choice])
    base, ahead = np.array(base), np.array(ahead)
    b = np.random.default_rng(0).choice(ahead - base, (10000, len(base))).mean(1)
    return {k: v for k, v in cfg.items() if k not in ("src", "cache")} | {
        "n": len(base), "without": float(base.mean()), "with": float(ahead.mean()), "ci": np.quantile(b, [.025, .975]).tolist()}


def self_taught_game(cfg):
    """A self-taught network plays on Heron-level noise; nobody showed it a game."""
    from quantumchess.arena import MinimaxPlayer, RandomPlayer, play
    from quantumchess.brain import QuantumBrain
    from quantumchess.value_net import ValueNet
    seed, board = cfg["seed"], chess.Board()
    for uci in st.OPENINGS[seed // 2 % 8].split():
        board.push_uci(uci)
    hero = QuantumBrain(open_device("noisy:1", seed=seed), "duel422", seed=seed)
    hero._net = ValueNet(**{k: np.array(v) for k, v in cfg["params"].items()})
    foe = RandomPlayer(seed) if cfg["foe"] == "random" else MinimaxPlayer(int(cfg["foe"][-1]), seed)
    g = play(hero if seed % 2 == 0 else foe, foe if seed % 2 == 0 else hero, start=board.fen(), max_plies=120, seed=seed)
    score = {"1-0": 1.0, "0-1": 0.0}.get(g.result, 0.5)
    return {"foe": cfg["foe"], "seed": seed, "score": score if seed % 2 == 0 else 1 - score, "reason": g.reason}


def work(job):
    return globals()[job[0]](job[1])


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3])
    else:
        paths = dict(src=sys.argv[2], cache=sys.argv[3])
        runs = [("learn", dict(paths, label=l, device=d, lookahead=a, seed=s)) for s in range(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
                for l, d, a in (("ideal", "ideal", True), ("Heron r3", "noisy:1", True), ("10x Heron r3", "noisy:10", True),
                                ("coin flips", "coin", True), ("no lookahead", "ideal", False))]
        tune = st.run_parallel(work, [("lookahead_at_play", dict(paths, split="tune", lam=l, device="ideal")) for l in (2, 6, 12, 24)])
        best = min(tune, key=lambda r: r["with"])["lam"]
        test = st.run_parallel(work, [("lookahead_at_play", dict(paths, split="test", lam=best, device=d)) for d in ("ideal", "noisy:1", "noisy:10", "coin")])
        for r in tune + test:
            print(r, flush=True)
        curves = st.run_parallel(work, runs, progress=lambda i, n: print(i, n, flush=True))
        nets = [r["params"] for r in curves if r["label"] == "Heron r3"]
        games = st.run_parallel(work, [("self_taught_game", dict(params=nets[s // 2 % len(nets)], foe=f, seed=s))
                                       for f in ("random", "minimax1", "minimax2") for s in range(16)])
        for f in ("random", "minimax1", "minimax2"):
            print(f, sorted(r["score"] for r in games if r["foe"] == f))
        json.dump({"section": "learning", "provenance": st.provenance(), "data": {"curves": curves, "tune": tune, "play": test, "games": games}},
                  open("results/learning.json", "w"), indent=1)
        for l in dict.fromkeys(r["label"] for r in curves):
            a = np.array([r["win_loss"] for r in curves if r["label"] == l])
            print(f"{l:14s}", a.mean(0)[[0, 1, 2, 4, 8, 16]].round(4), "final", a[:, -1].round(4))
    print(f"{time.time() - t:.0f}s")
