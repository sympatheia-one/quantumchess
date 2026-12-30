"""Quantum value network: a data re-uploading circuit that scores one move.

Each of the six features is angle-encoded on its own qubit and re-uploaded in every layer;
entanglement runs along a line, which embeds in the heavy-hex lattice without SWAPs:

    layer:  RY(w*x + b)  ->  RZZ(theta) on (i, i+1)  ->  RX(phi)
    score:  scale * sum_i v_i <Z_i>        (larger = better move)

All legal moves are scored by one parametric circuit: one transpilation, one PUB, one row of
angles per move. The score is a policy logit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from importlib.resources import files

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


@dataclass(frozen=True)
class ValueNet:
    w: np.ndarray      # [L, n] data weights
    b: np.ndarray      # [L, n] data biases
    theta: np.ndarray  # [L, n-1] RZZ angles
    phi: np.ndarray    # [L, n] RX angles
    v: np.ndarray      # [n] readout weights (already multiplied by scale)

    @property
    def layers(self) -> int:
        return self.w.shape[0]

    @property
    def n(self) -> int:
        return self.w.shape[1]

    @cached_property
    def circuit(self) -> QuantumCircuit:
        """Parametric only in the data angles; trained angles are baked in."""
        ang = ParameterVector("x", self.layers * self.n)
        qc = QuantumCircuit(self.n, name="value_net")
        for l in range(self.layers):
            for i in range(self.n):
                qc.ry(ang[l * self.n + i], i)
            for start in (0, 1):  # brickwork order: depth 2 per layer; RZZs commute
                for i in range(start, self.n - 1, 2):
                    qc.rzz(float(self.theta[l, i]), i, i + 1)
            for i in range(self.n):
                qc.rx(float(self.phi[l, i]), i)
        qc.measure_all()
        return qc

    def angles(self, features: np.ndarray) -> np.ndarray:
        """[moves, L*n] parameter rows for `circuit` (ParameterVector order)."""
        x = np.atleast_2d(features)
        return (self.w[None] * x[:, None, :] + self.b[None]).reshape(len(x), -1)

    def score_from_bits(self, bits: np.ndarray) -> np.ndarray:
        """bits: [moves, shots, n] with column i = qubit i."""
        return (1 - 2 * bits.mean(axis=1)) @ self.v

    def exact(self, features: np.ndarray) -> np.ndarray:
        """Noise-free, infinite-shot scores by direct statevector simulation."""
        return forward(np, self.w, self.b, self.theta, self.phi, np.atleast_2d(features)) @ self.v

    def save(self, path, **meta) -> None:
        d = {k: np.asarray(getattr(self, k)).round(6).tolist() for k in ("w", "b", "theta", "phi", "v")}
        with open(path, "w") as fh:
            json.dump({"meta": meta, **d}, fh, indent=1)


def forward(xp, w, b, theta, phi, x):
    """Batched <Z_i> for features x [B, n]. Works with numpy or jax.numpy as `xp`.

    Real and imaginary parts are kept separate: RY is real and RX, RZZ are cheap that way,
    which makes reverse-mode differentiation on CPU several times faster.
    """
    B, n = x.shape
    z = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)          # [2^n, n]

    def split(a, i):
        a = a.reshape(B, 2 ** (n - 1 - i), 2, 2 ** i)
        return a[:, :, 0], a[:, :, 1]

    def join(a0, a1):
        return xp.stack([a0, a1], axis=2).reshape(B, 2 ** n)

    re = xp.concatenate([xp.ones((B, 1), x.dtype), xp.zeros((B, 2 ** n - 1), x.dtype)], axis=1)
    im = xp.zeros_like(re)
    for l in range(w.shape[0]):
        ang = (w[l] * x + b[l]) / 2
        for i in range(n):
            c, s = xp.cos(ang[:, i])[:, None, None], xp.sin(ang[:, i])[:, None, None]
            (r0, r1), (i0, i1) = split(re, i), split(im, i)
            re, im = join(c * r0 - s * r1, s * r0 + c * r1), join(c * i0 - s * i1, s * i0 + c * i1)
        half = ((z[:, :-1] * z[:, 1:]).astype(x.dtype) @ theta[l]) / 2      # RZZ line: exp(-i half)
        c, s = xp.cos(half), xp.sin(half)
        re, im = c * re + s * im, c * im - s * re
        for i in range(n):
            c, s = xp.cos(phi[l, i] / 2), xp.sin(phi[l, i] / 2)             # RX: a0 -> c a0 - i s a1
            (r0, r1), (i0, i1) = split(re, i), split(im, i)
            re, im = join(c * r0 + s * i1, c * r1 + s * i0), join(c * i0 - s * r1, c * i1 - s * r0)
    return (re ** 2 + im ** 2) @ z.astype(x.dtype)


@lru_cache(maxsize=None)
def load_value_net() -> ValueNet:
    d = json.loads(files("quantumchess").joinpath("data/value_net.json").read_text())
    return ValueNet(**{k: np.array(d[k]) for k in ("w", "b", "theta", "phi", "v")})
