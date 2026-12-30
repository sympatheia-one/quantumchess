"""Train the quantum value network (simulated, JAX) and same-loss classical baselines.

    python scripts/train_value_net.py train.npz --out src/quantumchess/data/value_net.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np

from quantumchess.value_net import ValueNet, forward


def load(path, max_moves=64):
    d = np.load(path)
    split = np.cumsum(d["sizes"])[:-1]
    feats, cps = np.split(d["features"], split), np.split(d["cp"], split)
    P = len(feats)
    X, C, M = np.zeros((P, max_moves, 6), np.float32), np.full((P, max_moves), -1e4), np.zeros((P, max_moves), bool)
    for i, (f, c) in enumerate(zip(feats, cps)):
        k = min(len(f), max_moves)
        X[i, :k], C[i, :k], M[i, :k] = f[:k], c[:k], True
    return X, C, M


def win(cp):
    return 1 / (1 + np.exp(-0.00368 * cp))


def listwise_loss(logits, target, mask):
    logits = jnp.where(mask, logits, -1e9)
    return -(target * jnp.where(mask, jax.nn.log_softmax(logits), 0)).sum(1).mean()


def regret(logits, C, M):
    """Mean win-probability lost and mean capped centipawns lost by the top-ranked move."""
    pick = np.where(M, logits, -1e9).argmax(1)
    got, best = C[np.arange(len(C)), pick], np.where(M, C, -1e9).max(1)
    return float((win(best) - win(got)).mean()), float(np.minimum(best - got, 1000).mean()), float((best - got <= 0).mean())


def adam(loss, params, data, steps, lr, batch, seed):
    X, T, M = data
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    step = jax.jit(jax.value_and_grad(lambda f, x, t, m: loss(unravel(f), x, t, m)))
    m1, m2, rng = jnp.zeros_like(flat), jnp.zeros_like(flat), np.random.default_rng(seed)
    for i in range(1, steps + 1):
        idx = rng.integers(0, len(X), batch)
        val, g = step(flat, X[idx], T[idx], M[idx])
        m1, m2 = 0.9 * m1 + 0.1 * g, 0.999 * m2 + 0.001 * g * g
        rate = lr * 0.5 * (1 + np.cos(np.pi * i / steps))
        flat = flat - rate * (m1 / (1 - 0.9 ** i)) / (jnp.sqrt(m2 / (1 - 0.999 ** i)) + 1e-8)
        if i % 500 == 0:
            print(f"  step {i} loss {val:.4f}", flush=True)
    return unravel(flat)


def models(rng, layers):
    n = 6
    q = dict(w=jnp.array(1 + 0.2 * rng.normal(size=(layers, n))) / layers * 1.5, b=jnp.array(0.1 * rng.normal(size=(layers, n)) + np.pi / 2 / layers),
             theta=jnp.array(0.1 * rng.normal(size=(layers, n - 1))), phi=jnp.array(0.1 * rng.normal(size=(layers, n))),
             v=jnp.full(n, -3.0))
    def qnn(p, x):
        s = x.shape
        return (forward(jnp, p["w"], p["b"], p["theta"], p["phi"], x.reshape(-1, n)) @ p["v"]).reshape(s[:-1])
    lin = dict(v=jnp.ones(n))
    h = 10  # 80 parameters, against 75 for the circuit
    mlp = dict(A=jnp.array(rng.normal(size=(n, h)) * 0.5), a=jnp.zeros(h), B=jnp.array(rng.normal(size=h) * 0.5))
    product = {k: v for k, v in q.items() if k != "theta"}   # ablation: no entangling gates
    return {"qnn": (q, qnn, 0.02),
            "qnn_no_entanglement": (product, lambda p, x: qnn({**p, "theta": jnp.zeros((layers, n - 1))}, x), 0.02), "linear": (lin, lambda p, x: x @ p["v"], 0.05),
            "mlp": (mlp, lambda p, x: jnp.tanh(x @ p["A"] + p["a"]) @ p["B"], 0.02)}


def fit(name, layers, seed, steps, data, cut):
    X, T, M = data
    p, f, lr = models(np.random.default_rng(seed), layers)[name]
    p = adam(lambda p, x, t, m: listwise_loss(f(p, x), t, m), p, (X[:cut], T[:cut], M[:cut]), steps, lr, 32, seed)
    return {k: np.asarray(v) for k, v in p.items()}, np.asarray(f(p, X[cut:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="results/training.json")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    X, C, M = load(a.data)
    W = win(C)
    T = np.where(M, np.exp((W - np.where(M, W, -1).max(1, keepdims=True)) / 0.04), 0)
    T = (T / T.sum(1, keepdims=True)).astype(np.float32)
    cut = int(0.85 * len(X))
    te = slice(cut, None)
    rnd = np.random.default_rng(1).random(M.shape)
    report = {"positions": len(X), "train": cut, "test": len(X) - cut, "layers": a.layers, "seed": a.seed,
              "metric": ["win-probability loss", "capped centipawn loss", "top-move agreement with Stockfish depth 8"],
              "random": regret(rnd[te], C[te], M[te])}
    names = list(models(np.random.default_rng(a.seed), a.layers))
    with ProcessPoolExecutor(len(names), mp_context=get_context("spawn")) as pool:   # one process per model
        futures = {n: pool.submit(fit, n, a.layers, a.seed, a.steps, (X, T, M), cut) for n in names}
        for name, fut in futures.items():
            p, logits = fut.result()
            report[name] = regret(logits, C[te], M[te])
            report[name + "_params"] = int(sum(np.size(v) for v in p.values()))
            if name == "qnn":
                ValueNet(**p).save(a.out, layers=a.layers, seed=a.seed, positions=len(X))
    with open(a.report, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))
