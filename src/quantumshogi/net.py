"""The evaluator: the board is streamed into a six-qubit register, one small rotation per piece.

Minishogi has twelve pieces, on the board or in hand, and it never has fewer. Each piece carries a row of a learned
table: how far to turn each qubit because this piece stands here, attacked or not, defended or not. Rotations about
one axis add up, so the pieces may arrive in any order and the hardware sees one fused gate per qubit and axis.

    layer:    RY(sum of rows)  RZ(sum of rows)  on every qubit, then CZ between neighbours on a line
    circuit:  L layers and a last RY; measure all qubits
    value:    the mean over shots of a learned score c(bitstring) in [-1, 1], for the side to move

This file is the reference: plain numpy, exact state vectors, and the same circuit in Qiskit. `selfplay.py` holds
compiled copies for training.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .rules import HAND, K, Position

FEATURES = 25 * 20 * 4 + 20 + 1             # square x piece x (attacked, defended), hands, one constant
DATA = Path(__file__).with_name("data")


def features(p: Position) -> np.ndarray:
    """Thirteen table rows: one per piece and a constant. The board is mirrored so that my king is on the left."""
    kf, ef = p.board.index(K) % 5, p.board.index(K + 10) % 5
    flip = kf > 2 or (kf == 2 and ef > 2)
    mine, theirs = p.attacked(False), p.attacked(True)
    rows = []
    for s, c in enumerate(p.board):
        if c:
            enemy, own = (mine, theirs) if c > 10 else (theirs, mine)
            place = s // 5 * 5 + 4 - s % 5 if flip else s
            rows.append(80 * place + 4 * (c - 1) + 2 * (s in enemy) + (s in own))
    for side in (0, 1):
        for i in range(len(HAND)):
            rows += [2000 + 10 * side + 2 * i + j for j in range(p.hands[side][i])]
    return np.array(rows + [FEATURES - 1])


@dataclass
class Net:
    """An ensemble of circuits. W: [members, FEATURES, angles]; c: [members, 2**n]."""
    W: np.ndarray
    c: np.ndarray
    n: int = 6
    layers: int = 3
    entangle: bool = True

    @property
    def members(self) -> int:
        return len(self.W)

    @property
    def n_angles(self) -> int:
        return self.n * (2 * self.layers + 1)

    def angles(self, positions) -> np.ndarray:
        """[members, positions, angles]: the streamed rotations, already added up."""
        rows = np.array([features(p) for p in positions])
        return self.W[:, rows].sum(2)

    def values(self, positions) -> np.ndarray:
        """Exact values for the side to move, averaged over the ensemble."""
        return np.mean([probabilities(a, self.n, self.layers, self.entangle) @ c
                        for a, c in zip(self.angles(positions), self.c)], axis=0)

    def member(self, i: int) -> "Net":
        return Net(self.W[i:i + 1], self.c[i:i + 1], self.n, self.layers, self.entangle)

    def save(self, path) -> None:
        np.savez_compressed(path, W=self.W.astype(np.float16), c=self.c.astype(np.float32),
                            meta=[self.n, self.layers, int(self.entangle)])

    @classmethod
    def load(cls, path) -> "Net":
        with np.load(path) as f:
            n, layers, entangle = (int(x) for x in f["meta"])
            return cls(f["W"].astype(np.float32), f["c"], n, layers, bool(entangle))


def state(angles: np.ndarray, n: int, layers: int, entangle: bool = True) -> np.ndarray:
    """State vectors [batch, 2**n]; qubit q is bit q of the index."""
    a = np.atleast_2d(angles)
    psi = np.zeros((len(a), 2 ** n), complex)
    psi[:, 0] = 1
    bits = np.arange(2 ** n)
    cz = np.where([bin(i & i >> 1).count("1") % 2 for i in bits], -1.0, 1.0) if entangle else np.ones(2 ** n)

    def ry(psi, q, t):
        shape = psi.reshape(len(a), -1, 2, 2 ** q)
        c, s = np.cos(t / 2)[:, None, None], np.sin(t / 2)[:, None, None]
        lo, hi = shape[:, :, 0], shape[:, :, 1]
        return np.stack([c * lo - s * hi, s * lo + c * hi], 2).reshape(psi.shape)

    k = 0
    for layer in range(layers + 1):
        for q in range(n):
            psi = ry(psi, q, a[:, k + q])
        k += n
        if layer < layers:
            signs = (bits[:, None] >> np.arange(n) & 1) - 0.5           # RZ on every qubit, then CZ along the line
            psi = psi * np.exp(1j * a[:, k:k + n] @ signs.T) * cz
            k += n
    return psi


def probabilities(angles, n, layers, entangle=True) -> np.ndarray:
    return np.abs(state(angles, n, layers, entangle)) ** 2


@lru_cache(maxsize=8)
def circuit(n: int = 6, layers: int = 3, entangle: bool = True):
    """The same circuit for a device; one parameter per angle."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    x = ParameterVector("a", n * (2 * layers + 1))
    qc, k = QuantumCircuit(n, name=f"board_n{n}_L{layers}"), 0
    for layer in range(layers + 1):
        for q in range(n):
            qc.ry(x[k + q], q)
        k += n
        if layer < layers:
            for q in range(n):
                qc.rz(x[k + q], q)
            for first in (0, 1) if entangle else ():
                for q in range(first, n - 1, 2):
                    qc.cz(q, q + 1)
            k += n
    qc.measure_all()
    return qc


def checkpoints() -> dict[int, Path]:
    """Shipped weights by number of self-play positions seen, starting from the random network."""
    return {int(p.stem.split("_")[1]): p for p in sorted(DATA.glob("primed_*.npz"))}


def primed(positions: int | None = None) -> Net:
    """The pre-trained ensemble, or the state it was in after `positions` self-play positions."""
    have = checkpoints()
    return Net.load(have[max(have) if positions is None else min(have, key=lambda k: abs(k - positions))])
