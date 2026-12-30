"""The memory study: its circuit against the reference simulator, its gradients against finite differences."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import shogi_memory as M                                                              # noqa: E402
from quantumshogi.net import FEATURES, features, probabilities                        # noqa: E402
from quantumshogi.rules import Game                                                   # noqa: E402
from quantumshogi import selfplay as sp                                               # noqa: E402


def test_values_and_gradients():
    rng, n = np.random.default_rng(0), 3
    rows, moves, y, none = np.array([[1, 5, 9]]), np.array([4]), np.array([.3]), np.empty((0, 0))
    for model, deep in M.DEEP.items():
        qubits = model == "qubits"
        tables = [rng.uniform(-1, 1, (FEATURES, n * (2 * deep + 1))), rng.uniform(-1, 1, (M.MOVES, 2 * n)), rng.uniform(-1, 1, (M.MOVES, 2 ** n))]

        def error(tables):
            v = np.empty(1)
            M.value(rows, moves, *tables, n, deep, qubits, v, np.empty(1), y, none, none, none, False)
            return (v[0] - y[0]) ** 2

        v, g = np.empty(1), [np.empty((1, t.shape[1])) for t in tables]
        M.value(rows, moves, *tables, n, deep, qubits, v, np.empty(1), y, *g, True)
        a = tables[0][rows[0]].sum(0)
        a = np.r_[a, tables[1][4]] if qubits else a
        assert abs(probabilities(a, n, deep + qubits)[0] @ np.tanh(tables[2][4]) - v[0]) < 1e-9
        for t, row in enumerate((5, 4, 4)):
            for k in range(tables[t].shape[1]) if t != 1 or qubits else ():
                up, down = [x.copy() for x in tables], [x.copy() for x in tables]
                up[t][row, k] += 1e-5
                down[t][row, k] -= 1e-5
                assert abs((error(up) - error(down)) / 2e-5 - g[t][0, k]) < 1e-7


def test_labels_are_the_teachers_values_of_the_moves():
    from quantumshogi.net import primed
    net, game = primed(), Game()
    for m in ("d1c2", "b5c4", "c1d2", "d5d4"):
        game.push(game.now.parse(m))
    p = game.now
    rows, moves, q, count = np.empty((1, sp.ACTIVE), np.int64), np.zeros((1, 96), np.int64), np.zeros((1, 96)), np.empty(1, np.int64)
    M.label(sp.pack(p)[None], net.W, net.c, rows, moves, q, count)
    assert count[0] == len(p.legal_moves) == len(set(moves[0, :count[0]]))
    assert sorted(rows[0]) == sorted(features(p))
    want = [1.0 if not p.push(m).legal_moves else -net.values([p.push(m)])[0] for m in p.legal_moves]
    assert np.allclose(sorted(q[0, :count[0]]), sorted(want), atol=1e-5)
