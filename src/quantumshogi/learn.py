"""Training on the device: self-play, targets and gradients all come from measured bitstrings.

Each update is one job, because free plans give no session and every job pays a fixed overhead. The job carries

    play      every legal move of `games` boards, once per ensemble member: chooses the moves and gives the targets;
    stencil   for `batch` earlier positions, the circuit itself and each angle shifted by +90 and by -90 degrees.

For a circuit made of rotations, (v(+90) - v(-90)) / 2 is the exact derivative of the measured value, not a finite
difference. Where a product of two measured numbers is needed they come from different shots, so the gradient is
unbiased for any number of shots, however few. The new angles are the running sum of these small corrections: the
stream of games passes through the machine and only its sum is kept.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from .engine import board_job
from .match import Ledger
from .net import FEATURES, Net, circuit, features
from .rules import Game

OVERHEAD, PER_SHOT, PER_ROW = 2.0, 0.27e-3, 0.5e-3      # seconds of metered time, Faryad and Alomairy, arXiv:2611.16365


def metered_seconds(rows: int, shots: int, copies: int) -> float:
    """Estimated QPU time of one job whose rows are spread over `copies` tiles."""
    executed = math.ceil(rows / copies)
    return OVERHEAD + executed * (shots * PER_SHOT + PER_ROW)


def stencil(angles: np.ndarray) -> np.ndarray:
    """[1 + 2A, A]: the circuit, then every angle shifted up, then every angle shifted down."""
    step = np.eye(len(angles)) * np.pi / 2
    return np.concatenate([angles[None], angles + step, angles - step])


def gradients(index: np.ndarray, target: float, c: np.ndarray):
    """Unbiased gradient of (value - target)^2 from one measured stencil; index [1 + 2A, shots].

    Returns (d angles, d scores, value)."""
    A, half = (len(index) - 1) // 2, index.shape[1] // 2
    score = c[index]
    v = score.mean(1)
    slope = (v[1:A + 1] - v[A + 1:]) / 2
    first, second = score[0, :half].mean(), score[0, half:].mean()
    share = lambda part: np.bincount(part, minlength=len(c)) / len(part)
    dc = (first - target) * share(index[0, half:]) + (second - target) * share(index[0, :half])
    return 2 * (v[0] - target) * slope, dc, v[0]


class Trainer(Ledger):
    """Resumable. `path` is the journal, `path.with_suffix('.npz')` the weights and everything else that learns."""

    @classmethod
    def start(cls, path, device, net: Net, *, games=32, batch=32, shots=64, eps=0.15, lr=1e-3, memory=4096, max_ply=120,
              seed=0, budget=10800.0, copies=19, **kw):
        t = cls.new(path, device, seed=seed, budget=budget, games=games, batch=batch, shots=shots, eps=eps, lr=lr,
                    memory=memory, max_ply=max_ply, copies=copies, **kw)
        M, A = net.members, net.n_angles
        raw = np.arctanh(np.clip(net.c, -0.999, 0.999))
        t.brain = dict(W=net.W.astype(np.float32), raw=raw.astype(np.float32), step=np.array(0),
                       **{k: np.zeros((M, FEATURES, A), np.float32) for k in ("mW", "vW")},
                       **{k: np.zeros((M, 2 ** net.n), np.float32) for k in ("mc", "vc")},
                       rows=np.zeros((memory, 13), np.int64), y=np.zeros(memory), seen=np.array(0),
                       meta=np.array([net.n, net.layers, int(net.entangle)]))
        t.boards = [Game() for _ in range(games)]
        t._save_brain()
        return t

    def __init__(self, path):
        super().__init__(path)
        with np.load(self.weights) as f:
            self.brain = {k: f[k] for k in f.files if k != "lines"}
            lines = [str(x) for x in f["lines"]]
        done = int(self.brain["step"])
        self.state["plies"] = self.state["plies"][:done]        # weights are written last, so they decide
        while len(self.state["plies"]) < done:
            self.state["plies"].append({})
        self.boards = []
        for line in lines:
            g = Game()
            for m in line.split():
                g.push(g.now.parse(m))
            self.boards.append(g)

    @property
    def weights(self) -> Path:
        return self.path.with_suffix(".npz")

    @property
    def net(self) -> Net:
        n, layers, entangle = (int(x) for x in self.brain["meta"])
        return Net(self.brain["W"], np.tanh(self.brain["raw"]), n, layers, bool(entangle))

    @property
    def spent(self) -> float:
        """QPU seconds: metered on a real machine, estimated on a simulated one."""
        return self.state["qpu_seconds"] or sum(p.get("seconds", 0) for p in self.state["plies"])

    def _save_brain(self):
        lines = [" ".join(p.uci(m) for p, m in zip(g.positions, g.moves)) for g in self.boards]
        tmp = self.weights.with_suffix(".tmp.npz")
        np.savez(tmp, lines=np.array(lines or [""], str), **self.brain)
        os.replace(tmp, self.weights)

    def update(self, wait=True, on_wait=None, save=True) -> dict:
        """One job, one step of learning."""
        s, b, net = self.state, self.brain, self.net
        rng = np.random.default_rng([s["seed"], int(b["step"])])
        M, half = net.members, s["shots"] // 2

        # what to measure: all moves on all boards ...
        moves, fixed, asked, ask = [], [], [], []
        for i, g in enumerate(self.boards):
            moves.append(g.now.legal_moves)
            fixed.append(np.zeros(len(moves[-1])))
            for j, m in enumerate(moves[-1]):
                p = g.now.push(m)
                end = g.repetition(p)
                end = -1 if end is None and not p.legal_moves else end
                if end is None:
                    asked.append((i, j))
                    ask.append(p)
                else:
                    fixed[i][j] = -end
        play = net.angles(ask).reshape(-1, net.n_angles)
        # ... and the stencils of positions met before, each shown to a member Poisson(1) times
        have = min(int(b["seen"]), s["memory"])
        lessons = []
        if have:
            for k in rng.choice(have, min(s["batch"], have), replace=False):
                lessons += [(k, e, w) for e, w in enumerate(rng.poisson(1, M) if M > 1 else [1]) if w]
        params = np.concatenate([play, *(stencil(net.W[e][b["rows"][k]].sum(0)) for k, e, _ in lessons)])
        bits, = self.journal(wait, on_wait).run([board_job(net, params)], s["shots"])
        index = bits @ (1 << np.arange(net.n))

        # play: choose with one half of the shots, estimate with the other (choosing and judging with the same noise flatters)
        score = np.take_along_axis(net.c[np.repeat(np.arange(M), len(ask))], index[:len(play)], 1)
        a, z = (-x.mean(1).reshape(M, -1).mean(0) for x in (score[:, :half], score[:, half:]))
        first, second = [f.copy() for f in fixed], [f.copy() for f in fixed]
        for (i, j), x, y in zip(asked, a, z):
            first[i][j], second[i][j] = x, y
        for i, g in enumerate(self.boards):
            target = (second[i][np.argmax(first[i])] + first[i][np.argmax(second[i])]) / 2
            at = int(b["seen"]) % s["memory"]
            b["rows"][at], b["y"][at] = features(g.now), target
            b["seen"] += 1
            j = int(rng.integers(len(moves[i]))) if rng.random() < s["eps"] else int(np.argmax(first[i] + second[i]))
            g.push(moves[i][j])
            if g.result() is not None or len(g.moves) >= s["max_ply"]:
                self.boards[i] = Game()

        # learn
        b["step"] += 1
        size, loss = 1 + 2 * net.n_angles, []
        if lessons:
            gW, gc = np.zeros(net.W.shape), np.zeros(net.c.shape)
            for t, (k, e, w) in enumerate(lessons):
                part = index[len(play) + t * size:len(play) + (t + 1) * size]
                da, dc, v = gradients(part, b["y"][k], net.c[e])
                np.add.at(gW[e], b["rows"][k], w * da / s["batch"])
                gc[e] += w * dc * (1 - net.c[e] ** 2) / s["batch"]
                loss.append((v - b["y"][k]) ** 2)
            step = int(b["step"])
            for w, g, m, v, lr in (("W", gW, "mW", "vW", s["lr"]), ("raw", gc, "mc", "vc", 3 * s["lr"])):
                b[m] += 0.1 * (g - b[m]).astype(np.float32)
                b[v] += 0.001 * (g ** 2 - b[v]).astype(np.float32)
                b[w] -= (lr * b[m] / (1 - 0.9 ** step) / (np.sqrt(b[v] / (1 - 0.999 ** step)) + 1e-6)).astype(np.float32)
        log = dict(rows=len(params), loss=float(np.mean(loss)) if loss else None,
                   seconds=metered_seconds(len(params), s["shots"], s["copies"]))
        if save:
            self._save_brain()
            self.finish(log)
        else:                                               # studies on a simulator keep everything in memory
            s["plies"].append(log)
            s["calls"] = []
        return log


def estimate(net: Net, games: int, batch: int, shots: int, copies: int, moves: float = 34) -> tuple[int, float]:
    """(rows, QPU seconds) of a typical update."""
    met = 1 - math.exp(-1) if net.members > 1 else 1
    rows = int(games * moves * net.members + batch * net.members * met * (1 + 2 * net.n_angles))
    return rows, metered_seconds(rows, shots, copies)


def board_circuit(net: Net):
    return circuit(net.n, net.layers, net.entangle)
