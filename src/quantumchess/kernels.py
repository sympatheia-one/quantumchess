"""Quantum kernels that turn a slate of candidate moves into one sampled move.

AmplitudeKernel - stores legality *and* value of 2^n candidate moves in the amplitudes of
    n+1 qubits and samples a move from the resulting policy, optionally amplitude-amplified:

        A|0> = 2^{-n/2} sum_m |m> ( sqrt(1-p_m)|0> + sqrt(p_m)|1> ),   p_m = legal(m) e^{s_m - s_max}

    An illegal move has exactly zero amplitude on flag=1. Amplification rotates only between
    the flag=0 and flag=1 subspaces, so it raises the acceptance rate without distorting the
    policy. The table is loaded with a uniformly controlled RY (2^n CX, no ancillas).

DuelKernel - Grover search over 4 candidates (one iteration succeeds with certainty), run
    either on 2 bare qubits or on 2 logical qubits of the [[4,2,2]] error-detecting code,
    where every logical gate is transversal and odd-parity shots are discarded.

Both kernels expose the same interface: `jobs(slates)` -> [(key, circuit, params)] and
`decode(bits, slate)` -> accepted candidate indices, in shot order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import ParameterVector


@dataclass
class Slate:
    """Candidates offered to one circuit. `logits` is -inf for moves the oracle rejects."""
    entries: list            # arbitrary labels (from, to); may be shorter than the slate size
    logits: np.ndarray


# -- uniformly controlled rotation -----------------------------------------------------------
@lru_cache(maxsize=None)
def _gray_transform(n: int) -> np.ndarray:
    """alpha = M @ theta maps multiplexed angles to the RY angles of the Gray-code circuit."""
    N = 2 ** n
    gray = np.arange(N) ^ (np.arange(N) >> 1)
    parity = np.array([[bin(j & g).count("1") & 1 for j in range(N)] for g in gray])
    return (1 - 2 * parity) / N


def _ucry(qc: QuantumCircuit, alpha, n: int, target: int, reverse: bool = False) -> None:
    N = 2 ** n
    ctrl = [n - 1 if i == N - 1 else ((i + 1) & -(i + 1)).bit_length() - 1 for i in range(N)]
    if reverse:
        for i in reversed(range(N)):
            qc.cx(ctrl[i], target)
            qc.ry(-alpha[i], target)
    else:
        for i in range(N):
            qc.ry(alpha[i], target)
            qc.cx(ctrl[i], target)


def _reflect_zero(qc: QuantumCircuit, qubits) -> None:
    """Phase -1 on |0...0>."""
    *ctrl, last = qubits
    qc.x(qubits)
    qc.h(last)
    qc.mcx(ctrl, last)
    qc.h(last)
    qc.x(qubits)


def _copy_readout(qc: QuantumCircuit, protect: list[int], first_ancilla: int, copies: int) -> None:
    """Repetition-code readout: fan each protected bit out to `copies-1` ancillas."""
    anc = first_ancilla
    for q in protect:
        for _ in range(copies - 1):
            qc.cx(q, anc)
            anc += 1


@dataclass
class AmplitudeKernel:
    n: int = 3
    iterations: int | str = "auto"   # Grover iterations, or "auto" = best expected signal
    readout_copies: int = 1          # >1: repetition-code readout of the flag, unanimous vote
    cz_error: float = 2e-3           # only used to choose iterations when "auto"
    max_iterations: int = 2
    name: str = "amplitude"
    _circuits: dict = field(default_factory=dict, repr=False)

    @property
    def size(self) -> int:
        return 2 ** self.n

    def circuit(self, k: int) -> QuantumCircuit:
        if k not in self._circuits:
            n, idx = self.n, list(range(self.n))
            extra = self.readout_copies - 1
            qc = QuantumCircuit(n + 1 + extra, name=f"amp_n{n}_k{k}_r{self.readout_copies}")
            a = ParameterVector("a", 2 ** n)
            qc.h(idx)
            _ucry(qc, a, n, n)
            for _ in range(k):
                qc.z(n)                      # phase oracle: the flag carries rules and value
                _ucry(qc, a, n, n, reverse=True)
                qc.h(idx)
                _reflect_zero(qc, [*idx, n])
                qc.h(idx)
                _ucry(qc, a, n, n)
            if extra:
                _copy_readout(qc, [n], n + 1, self.readout_copies)
            qc.measure_all()
            self._circuits[k] = qc
        return self._circuits[k]

    def probabilities(self, slate: Slate) -> np.ndarray:
        """p_m, the exact policy weights stored in the amplitudes (0 for illegal/padding)."""
        logits = np.full(self.size, -np.inf)
        logits[: len(slate.logits)] = slate.logits
        top = logits.max()
        return np.exp(logits - top) if np.isfinite(top) else np.zeros(self.size)

    def flag_probability(self, slate: Slate, k: int) -> float:
        return float(np.sin((2 * k + 1) * np.arcsin(np.sqrt(self.probabilities(slate).mean()))) ** 2)

    def choose_iterations(self, slate: Slate) -> int:
        """Maximise F*S/(F*S + (1-F)/2): the accepted fraction that carries signal.

        F is the no-error probability of the depth-k circuit. On today's error rates the
        optimum lies below the textbook pi/4 sqrt(N) count.
        """
        if self.iterations != "auto":
            return int(self.iterations)
        best, best_k = -1.0, 0
        for k in range(self.max_iterations + 1):
            two_qubit = (2 * k + 1) * 2 ** self.n * 1.6 + k * 10 * self.n   # routed CZ estimate
            fid = (1 - self.cz_error) ** two_qubit
            signal = fid * self.flag_probability(slate, k)
            quality = signal / (signal + (1 - fid) / 2) if signal else 0
            if quality > best + 1e-12:
                best, best_k = quality, k
        return best_k

    def jobs(self, slates):
        out = []
        for s in slates:
            k = self.choose_iterations(s)
            theta = 2 * np.arcsin(np.sqrt(self.probabilities(s)))
            out.append(((self.name, self.n, k, self.readout_copies), self.circuit(k), _gray_transform(self.n) @ theta))
        return out

    def describe(self, slate: Slate) -> dict:
        """The data loaded into this slate's circuit, for display."""
        p, k = self.probabilities(slate), self.choose_iterations(slate)
        slots = [[e, bool(np.isfinite(l)), round(float(q), 4)] for e, l, q in zip(slate.entries, slate.logits, p)]
        return {"kind": "amplitude", "n": self.n, "k": k, "slots": slots,
                "angles": (_gray_transform(self.n) @ (2 * np.arcsin(np.sqrt(p)))).round(4).tolist()}

    def decode(self, bits: np.ndarray, slate: Slate) -> np.ndarray:
        """Accept shots with every flag copy = 1 and an index inside the slate."""
        index = bits[:, : self.n] @ (1 << np.arange(self.n))
        ok = bits[:, self.n:].all(axis=1) & (index < len(slate.entries))
        return index[ok]


# -- [[4,2,2]] -------------------------------------------------------------------------------
#   stabilisers XXXX, ZZZZ;  Z1 = Z0 Z2, Z2 = Z0 Z1;  X1 = X0 X1, X2 = X0 X2
#   logical |b1 b2> is the even-parity pair {x, ~x} with b1 = x0^x2, b2 = x0^x1
#   H on all four qubits  = logical H(1)H(2) followed by SWAP
#   S, S^, S^, S          = logical CZ
_LOGICAL_CZ = ("s", "sdg", "sdg", "s")
_LOGICAL_Z = {1: (0, 2), 2: (0, 1)}


def _bare_duel(target: int) -> QuantumCircuit:
    qc = QuantumCircuit(2, name=f"duel_bare_{target}")
    qc.h([0, 1])
    for t in (target, 0):                 # phase oracle for `target`, then reflect about |00>
        flips = [q for q in (0, 1) if not t >> q & 1]
        if flips:
            qc.x(flips)
        qc.cz(0, 1)
        if flips:
            qc.x(flips)
        qc.h([0, 1])
    qc.measure_all()
    return qc


def _encoded_duel(target: int, verify: bool) -> QuantumCircuit:
    qc = QuantumCircuit(5 if verify else 4, name=f"duel_422_{target}{'_v' if verify else ''}")
    qc.h(1)                               # logical |00> = (|0000> + |1111>)/sqrt2 on a line
    qc.cx(1, 0)
    qc.cx(1, 2)
    qc.cx(2, 3)
    if verify:                            # Z0 Z3 parity catches the weight-2 fault of cx(1,2)/cx(2,3)
        qc.cx(0, 4)
        qc.cx(3, 4)
    data = range(4)
    qc.h(data)
    for t in (target, 0):
        for q, g in enumerate(_LOGICAL_CZ):
            getattr(qc, g)(q)
        for bit, logical in ((0, 1), (1, 2)):   # CZ -> phase on |t>: logical Z iff the *other* bit is 0
            if not t >> bit & 1:
                qc.z(_LOGICAL_Z[logical])
        qc.h(data)
    qc.measure_all()
    return qc


@dataclass
class DuelKernel:
    encoded: bool = False
    verify: bool = False
    size: int = 4

    @property
    def name(self) -> str:
        return ("duel422v" if self.verify else "duel422") if self.encoded else "duel"

    def circuit(self, target: int) -> QuantumCircuit:
        return _duel_circuit(self.encoded, self.verify, target)

    def jobs(self, slates):
        out = []
        for s in slates:
            finite = np.isfinite(s.logits)
            # nothing legal here: the oracle marks no item; a padding target would still
            # advertise a move, so such slates are never submitted (see Brain._round)
            target = int(np.argmax(np.where(finite, s.logits, -np.inf))) if finite.any() else None
            out.append(None if target is None else ((self.name, target), self.circuit(target), np.zeros(0)))
        return out

    def describe(self, slate: Slate) -> dict:
        finite = np.isfinite(slate.logits)
        return {"kind": self.name, "slots": [[e, bool(f), 0.0] for e, f in zip(slate.entries, finite)],
                "target": int(np.argmax(np.where(finite, slate.logits, -np.inf))) if finite.any() else None}

    def decode(self, bits: np.ndarray, slate: Slate) -> np.ndarray:
        if self.encoded:
            ok = bits[:, :4].sum(axis=1) % 2 == 0
            if self.verify:
                ok &= bits[:, 4] == 0
            index = (bits[:, 0] ^ bits[:, 2]) * 2 + (bits[:, 0] ^ bits[:, 1])
        else:
            ok = np.ones(len(bits), bool)
            index = bits[:, 0] + 2 * bits[:, 1]
        ok = ok & (index < len(slate.entries))
        return index[ok].astype(int)


@lru_cache(maxsize=None)
def _duel_circuit(encoded: bool, verify: bool, target: int) -> QuantumCircuit:
    return _encoded_duel(target, verify) if encoded else _bare_duel(target)


def make_kernel(name: str, **kw):
    """amplitude | amplitude-r2 | duel | duel422 | duel422v"""
    if name.startswith("amplitude"):
        copies = int(name.split("-r")[1]) if "-r" in name else 1
        return AmplitudeKernel(readout_copies=copies, name=name, **kw)
    if name in ("duel", "duel422", "duel422v"):
        return DuelKernel(encoded=name != "duel", verify=name.endswith("v"))
    raise ValueError(f"unknown kernel {name!r}")
