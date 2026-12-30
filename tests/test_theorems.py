"""Numerical attacks on the statements of paper/minishogi.tex that carry a proof. (The rules oracle has test_rules_oracle.py.)

A proof covers every case and a test only those it tries. The test guards against a slip in the proof or in the wording.
"""
import math

import numpy as np

from quantumshogi.net import FEATURES, features, primed, probabilities
from quantumshogi.rules import Position


def test_streaming_holds_for_any_additive_rule():
    """Streaming: after any updates W += U_t, the angles are the old ones plus one small turn per update."""
    rng, p = np.random.default_rng(0), Position()
    W0 = primed(0).W[0].astype(float)
    updates = [rng.normal(size=W0.shape) * 1e-3 for _ in range(50)]
    n = np.bincount(features(p), minlength=FEATURES)
    small = [n @ U for U in rng.permutation(np.array(updates))]
    assert np.allclose(n @ W0 + sum(small), n @ (W0 + sum(updates)), atol=1e-12)


def test_sampled_streams_stay_within_the_bound():
    rng, (n, layers), shots = np.random.default_rng(1), (3, 2), 40_000
    for _ in range(25):
        a, c = rng.normal(size=n * (2 * layers + 1)), rng.uniform(-1, 1, 2 ** n)
        sigma = rng.uniform(0, 0.8, a.size) * rng.choice([1, 0.3])
        v = probabilities(a + sigma * rng.choice([-1, 1], (shots, a.size)), n, layers) @ c
        error = abs(v.mean() - (probabilities(a, n, layers) @ c)[0])
        assert error <= abs(c).max() * (sigma ** 2).sum() / 2 + 4 * v.std() / math.sqrt(shots)


def test_training_buys_lookahead_on_random_games():
    """Training buys lookahead, on random graphs of positions, with deliberate errors in every round."""
    rng, size = np.random.default_rng(2), 30
    for _ in range(500):
        kids = [list(rng.choice(size, rng.integers(0, 4), replace=False)) for _ in range(size)]
        lost = np.array([not k for k in kids])                          # no legal move: the rules say -1
        best = lambda v: np.array([max(-v[j] for j in k) if k else -1.0 for k in kids])
        v = np.where(lost, -1.0, rng.uniform(-1, 1, size))
        full, eps, depth = v.copy(), 0.0, int(rng.integers(1, 5))
        for _ in range(depth):
            new = np.where(lost, -1.0, np.clip(best(v) + rng.uniform(0, 0.1) * rng.uniform(-1, 1, size), -1, 1))
            eps, v, full = eps + abs(new - best(v)).max(), new, best(full)

        def mate(s, plies):
            return plies > 0 and any(not kids[j] or (plies > 2 and all(mate(r, plies - 2) for r in kids[j])) for j in kids[s])

        assert abs(v - full).max() <= eps + 1e-12
        for s in range(size):
            if mate(s, depth):
                assert v[s] >= 1 - eps - 1e-12
            if kids[s]:
                search = [-full[j] for j in kids[s]]
                assert max(search) - search[int(np.argmax([-v[j] for j in kids[s]]))] <= 2 * eps + 1e-12


def test_noise_and_shots_bound():
    rng, moves, shots, delta, wrong = np.random.default_rng(3), 20, 256, 0.05, 0
    for _ in range(1000):
        q, c = rng.uniform(0, 0.05), rng.uniform(-1, 1, 64)
        clean, faulty = rng.dirichlet(np.full(64, 0.1), moves), rng.dirichlet(np.full(64, 0.1), moves)
        seen = np.array([rng.multinomial(shots, x) @ c / shots for x in (1 - q) * clean + q * faulty])
        beta = 2 * q + math.sqrt(2 * math.log(2 * moves / delta) / shots)
        v = clean @ c
        wrong += v.max() - v[seen.argmax()] > 2 * beta
    assert wrong <= delta * 1000


def test_quarter_turns_give_the_exact_slope():
    rng = np.random.default_rng(4)
    a, c = rng.normal(size=42), rng.uniform(-1, 1, 64)
    value = lambda x: (probabilities(x, 6, 3) @ c)[0]
    for e in np.eye(42):
        assert abs((value(a + e * np.pi / 2) - value(a - e * np.pi / 2)) / 2 - (value(a + 1e-5 * e) - value(a - 1e-5 * e)) / 2e-5) < 1e-8


def test_half_turns_give_the_exact_curvature_and_score_gradients_are_unbiased():
    rng = np.random.default_rng(5)
    a, c, y = rng.normal(size=42), rng.uniform(-1, 1, 64), 0.3
    value = lambda x: (probabilities(x, 6, 3) @ c)[0]
    for e in np.eye(42)[::5]:
        assert abs((value(a + np.pi * e) - value(a)) / 2 - (value(a + 1e-3 * e) - 2 * value(a) + value(a - 1e-3 * e)) / 1e-6) < 1e-5
    p, shots, runs = probabilities(a, 6, 3)[0], 8, 200_000
    first, second = (rng.multinomial(shots, p, runs) / shots for _ in range(2))
    sample = 2 * (first @ c - y)[:, None] * second
    exact = 2 * (p @ c - y) * p
    assert (abs(sample.mean(0) - exact) < 5 * sample.std(0) / math.sqrt(runs) + 1e-6).all()


def test_the_dephased_circuit_is_a_product_of_classical_bits_with_the_right_slopes():
    from quantumshogi import selfplay as sp
    rng = np.random.default_rng(6)
    a, c = rng.uniform(-2, 2, 42), rng.uniform(-1, 1, 64)
    p = np.zeros(64)
    p[0] = 1
    for layer in range(4):                                      # flip each bit with probability sin^2(angle / 2)
        for q in range(6):
            flip = np.sin(a[12 * layer + q] / 2) ** 2
            p = (1 - flip) * p + flip * p[np.arange(64) ^ 1 << q]
    da, dc = np.empty(42), np.empty(64)
    v = sp.value_and_gradient(a, c, 6, 3, -1, da, dc)
    assert abs(v - p @ c) < 1e-12 and np.allclose(dc, p)
    assert abs(sp.exact_values(a[:, None], c[:, None], 6, 3, -1)[0] - v) < 1e-12
    value = lambda x: sp.value_and_gradient(x, c, 6, 3, -1, np.empty(42), np.empty(64))
    assert np.allclose(da, [(value(a + np.pi / 2 * e) - value(a - np.pi / 2 * e)) / 2 for e in np.eye(42)])
    assert all(da[12 * layer + 6 + q] == 0 for layer in range(3) for q in range(6))


def test_bits_that_remember_the_stream():
    """kind -2 is the streamed circuit dephased after every small rotation; kind -3 is any update of single bits."""
    from quantumshogi import selfplay as sp
    rng, n, layers = np.random.default_rng(8), 2, 2
    W, rows, c = rng.uniform(-1, 1, (5, n * (2 * layers + 1))).astype(np.float32), np.array([3, 0, 4]), rng.uniform(-1, 1, 2 ** n)

    def brute(W, kind):                                     # the full distribution of the bits, one piece at a time
        p = np.zeros(2 ** n)
        p[0] = 1
        for l in range(layers + (kind == -2)):
            for f in rows:
                for q in range(n):
                    up = np.sin(W[f, 2 * n * l + q] / 2) ** 2
                    down = up if kind == -2 else np.sin(W[f, 2 * n * l + n + q] / 2) ** 2
                    new = np.zeros_like(p)
                    for b in range(len(p)):
                        leave = down if b >> q & 1 else up
                        new[b] += p[b] * (1 - leave)
                        new[b ^ 1 << q] += p[b] * leave
                    p = new
        return p @ c

    for kind in (-2, -3):
        da, dc = np.empty((3, W.shape[1])), np.empty(2 ** n)
        assert abs(sp.remember_gradients(W, rows, c, n, layers, kind, da, dc) - brute(W, kind)) < 1e-6
        for i, f in enumerate(rows):
            for k in range(W.shape[1]):
                d = np.zeros(W.shape, float)
                d[f, k] = 1e-5
                assert abs((brute(W + d, kind) - brute(W - d, kind)) / 2e-5 - da[i, k]) < 1e-5


def test_one_qubit_answers_two_questions_better_than_one_bit():
    from itertools import product
    facts = list(product((1, -1), repeat=2))
    best = 0                                                # every way to keep one bit, every way to answer from it
    for keep in product((0, 1), repeat=4):
        for answer in product((1, -1), repeat=4):           # answer[2 * bit + question]
            best = max(best, np.mean([answer[2 * keep[i] + j] == x[j] for i, x in enumerate(facts) for j in (0, 1)]))
    assert best == 0.75
    for x in facts:                                         # our first layer, then RY for the question; angles RY, RZ, RY
        for j, turn in enumerate((0, -math.pi / 2)):
            p = probabilities(np.array([math.pi / 2 - x[0] * math.pi / 4, (1 - x[1]) * math.pi / 2, turn]), 1, 1)[0]
            assert abs(p[0 if x[j] == 1 else 1] - math.cos(math.pi / 8) ** 2) < 1e-12
