"""The quantum player: every legal move becomes a board, every board a circuit, and the best measured value is played.

One move is one job. With 4 ensemble members and 35 legal moves that is 140 six-qubit circuits, and a 156-qubit chip
runs about two dozen of them side by side. `replies=k` spends a second job on all answers to the k best moves.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from quantumchess.devices import Device, calibration, open_device

from . import selfplay
from .net import Net, circuit, primed
from .rules import Game, Move

FAST = "sim"


@dataclass
class Scored:
    move: str                       # as text
    value: float                    # for the player to move: 1 = win, -1 = loss
    error: float                    # one standard error from shots; 0 if the rules decide
    spread: float = 0.0             # standard deviation between ensemble members


@dataclass
class Thought:
    move: Move
    scored: list[Scored] = field(default_factory=list)      # best first
    circuits: int = 0


def board_job(net: Net, angles: np.ndarray):
    """angles [rows, A] as a job for `Device.run`."""
    return ("board", net.n, net.layers, net.entangle), circuit(net.n, net.layers, net.entangle), angles


def read(net: Net, bits: np.ndarray, members: np.ndarray):
    """Mean score and its standard error for every row of measured bits [rows, shots, n]."""
    index = bits @ (1 << np.arange(net.n))
    score = np.take_along_axis(net.c[members], index, 1)
    return score.mean(1), score.std(1) / np.sqrt(score.shape[1])


def evaluate(net: Net, device: Device, positions, shots: int):
    """Values for the side to move: ensemble mean, standard error, spread between members."""
    if not positions:
        return (np.zeros(0),) * 3
    a = net.angles(positions)
    M, P, A = a.shape
    who = np.repeat(np.arange(M), P)
    v, e = read(net, device.run([board_job(net, a.reshape(M * P, A))], shots)[0], who)
    v, e = v.reshape(M, P), e.reshape(M, P)
    return v.mean(0), np.sqrt((e ** 2).sum(0)) / M, v.std(0)


class QuantumPlayer:
    def __init__(self, device: Device, net: Net | None = None, *, shots=256, replies=0):
        self.device, self.net, self.shots, self.replies = device, net or primed(), shots, replies

    def _after(self, game: Game, moves):
        """Values of moves for the player making them. The rules settle mates and repetitions; circuits do the rest."""
        nexts = [game.now.push(m) for m in moves]
        value, error, spread = np.zeros(len(moves)), np.zeros(len(moves)), np.zeros(len(moves))
        ask = []
        for i, p in enumerate(nexts):
            end = game.repetition(p)
            if end is None and not p.legal_moves:
                end = -1
            if end is None:
                ask.append(i)
            else:
                value[i] = -end
        v, e, s = evaluate(self.net, self.device, [nexts[i] for i in ask], self.shots)
        value[ask], error[ask], spread[ask] = -v, e, s
        return value, error, spread, len(ask) * self.net.members

    def think(self, game: Game) -> Thought:
        moves = game.now.legal_moves
        value, error, spread, circuits = self._after(game, moves)
        order = np.argsort(-value, kind="stable")
        if self.replies and value[order[0]] < 1:
            tried = [i for i in order[:self.replies] if value[i] > -1]
            lines = []
            for i in tried:
                g = Game(game.positions + [game.now.push(moves[i])], game.moves + [moves[i]])
                lines += [(i, g, m) for m in g.now.legal_moves]
            worst = {}
            v, e, s, n = self._replies(lines)
            circuits += n
            for (i, _, _), x, y, z in zip(lines, v, e, s):
                if i not in worst or -x < worst[i][0]:
                    worst[i] = (-x, y, z)
            for i, (x, y, z) in worst.items():
                value[i], error[i], spread[i] = x, y, z
            order = sorted(tried, key=lambda i: -value[i]) + [i for i in order if i not in tried]
        scored = [Scored(game.now.uci(moves[i]), float(value[i]), float(error[i]), float(spread[i])) for i in order]
        return Thought(moves[order[0]], scored, circuits)

    def _replies(self, lines):
        """Like `_after`, for (index, game, reply) triples, so that all of them share one job."""
        value, error, spread, ask, boards = *(np.zeros(len(lines)) for _ in range(3)), [], []
        for j, (_, g, m) in enumerate(lines):
            p = g.now.push(m)
            end = g.repetition(p)
            if end is None and not p.legal_moves:
                end = -1
            if end is None:
                ask.append(j)
                boards.append(p)
            else:
                value[j] = -end
        v, e, s = evaluate(self.net, self.device, boards, self.shots)
        value[ask], error[ask], spread[ask] = -v, e, s
        return value, error, spread, len(ask) * self.net.members


# -- a fast stand-in for the chip -------------------------------------------------------------------------------------
def heron_noise(scale: float = 1.0, snapshot: str = "FakePittsburgh", n: int = 6, fold: int = 1) -> np.ndarray:
    """The five numbers of selfplay.noisy_probabilities from a Heron calibration, all error rates times `scale`.
    `snapshot` is a class of qiskit-ibm-runtime or a JSON file with medians; `fold` repeats every CZ, as on hardware."""
    cal = json.loads(Path(snapshot).read_text()) if snapshot.endswith(".json") else calibration(snapshot)
    t1, t2, cz = cal["t1"] / scale, min(cal["t2"] / scale, 2 * cal["t1"] / scale), cal["durations"]["cz"] * fold
    idle = cz * 2 / n                                       # the two end qubits wait during one of two CZ rounds
    keep = np.exp(-idle / t2) / np.sqrt(np.exp(-idle / t1))
    return np.array([1 - (1 - min(1, 2 * scale * cal["sx"])) ** 2, 1 - (1 - min(1, 4 / 3 * scale * cal["cz"])) ** fold,
                     1 - np.exp(-idle / t1), 1 - keep, min(0.5, scale * cal["readout"])])


@dataclass
class FastDevice(Device):
    """Simulates board circuits only, in compiled Python: `sim:K` is Heron noise times K, `sim:0` has none,
    `sim:1@results/calibration_ibm_fez.json` has the error rates of that file."""
    noise: float = 1.0
    snapshot: str = "FakePittsburgh"
    seed: int = 0

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)
        self._noise = heron_noise(self.noise, self.snapshot, fold=self.fold) if self.noise else selfplay.IDEAL

    def _run(self, jobs, shots):
        out = []
        for (kind, n, layers, entangle), _, params in jobs:
            index = np.empty((len(params), shots), np.int64)
            selfplay.sample_circuits(params, n, layers, 0 if entangle else 1, self._noise,
                                     selfplay.seeds(int(self._rng.integers(2 ** 31)), len(params)), index)
            out.append((index[:, :, None] >> np.arange(n) & 1).astype(np.uint8))
        return out


def open_player_device(spec: str, *, seed=0, max_execution_time=300) -> Device:
    """`sim:K`, or anything quantumchess.devices understands: ideal, noisy:K, coin, fake:NAME, ibm:NAME."""
    kind, _, arg = spec.partition(":")
    if kind == FAST:
        arg, _, fold = arg.partition("+fold")
        arg, _, snapshot = arg.partition("@")
        return FastDevice(spec, int(fold or 1), noise=float(arg or 1), snapshot=snapshot or "FakePittsburgh", seed=seed)
    return open_device(spec, seed=seed, max_execution_time=max_execution_time)
