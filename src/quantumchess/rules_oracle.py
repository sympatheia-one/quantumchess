"""The rules of chess as a reversible quantum oracle.

    U_rules |from>|to>|position>|0...0>|f>  =  |from>|to>|position>|0...0>|f XOR legal>

The position lives in *data qubits*, so a single fixed circuit is valid for every
position, and both the move and the board may be in superposition.  The circuit uses
only X-type gates with positive/negative controls (MCX) and uncomputes all of its work
qubits, which is what makes it usable as a phase oracle inside amplitude amplification.

Rules covered: piece geometry, blocking, captures, pawn pushes / double pushes /
captures / en passant, castling (rights, empty squares, not out of or through check) and
king safety (no move may leave one's own king attacked, including pins and en-passant
discoveries).  Promotion is implied by from/to; the player always takes a queen.

The board is stored from the point of view of the side to move (mirrored vertically for
Black), so "forward" is always +8.

Width is several hundred qubits: this is a *logical* circuit for a fault-tolerant machine.
Because it is a permutation of basis states it can still be simulated exactly on all 4096
moves at once: each qubit is a 4096-bit integer and every MCX is a handful of bitwise ANDs.
`kernels.py` uses the resulting truth table to compile Heron-sized specialised oracles.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import chess
import numpy as np

N_MOVES = 4096
_ALL = (1 << N_MOVES) - 1
COUNTER_BITS = 5
ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHT_STEPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))


def _step(sq: int, df: int, dr: int, n: int = 1) -> int | None:
    f, r = sq % 8 + df * n, sq // 8 + dr * n
    return r * 8 + f if 0 <= f < 8 and 0 <= r < 8 else None


@dataclass(frozen=True)
class OracleStats:
    qubits: int
    search_qubits: int
    data_qubits: int
    work_qubits: int
    gates: int
    toffolis: int
    t_count: int


class RulesOracle:
    """Builds the gate list once; evaluates or exports it on demand."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.registers: dict[str, list[int]] = {}
        # gate = (positive control tuple, negative control tuple, target)
        self.gates: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
        reg = self._reg
        self.frm, self.to = reg("from", 6), reg("to", 6)
        self.own, self.opp = reg("own", 64), reg("opp", 64)
        self.typ = [reg(f"type{b}", 64) for b in range(3)]
        self.king = reg("king", 64)
        self.ep = reg("ep", 8)
        self.castle = reg("castle", 2)
        self.F, self.T = reg("from_1hot", 64), reg("to_1hot", 64)
        self.cnt, self.cnt_k, self.cnt_q = (reg(n, COUNTER_BITS) for n in ("checkers", "att_k", "att_q"))
        self.hit, self.pseudo, self.is_ep, self.cap, self.mk = (
            reg(n, 1)[0] for n in ("hit", "pseudo", "is_ep", "captured", "king_moved"))
        self.flag = reg("legal", 1)[0]
        self._build()

    # -- circuit construction -------------------------------------------------------
    def _reg(self, name: str, size: int) -> list[int]:
        start = len(self.names)
        self.names += [f"{name}[{i}]" for i in range(size)]
        self.registers[name] = list(range(start, start + size))
        return self.registers[name]

    def _mcx(self, pos, neg, target) -> None:
        self.gates.append((tuple(pos), tuple(neg), target))

    def _type_is(self, sq: int, piece: int) -> tuple[list[int], list[int]]:
        pos, neg = [], []
        for b in range(3):
            (pos if piece >> b & 1 else neg).append(self.typ[b][sq])
        return pos, neg

    def _count(self, pos, neg, counter) -> None:
        """counter += AND(pos, ~neg); a counter is a reversible stand-in for OR."""
        self._mcx(pos, neg, self.hit)
        for b in reversed(range(len(counter))):
            self._mcx([self.hit, *counter[:b]], [], counter[b])
        self._mcx(pos, neg, self.hit)

    def _empty(self, squares) -> list[int]:
        return [q for s in squares for q in (self.own[s], self.opp[s])]

    def _attackers(self, k: int):
        """Yield control sets that are satisfied iff an enemy piece attacks square k."""
        for df, dr in KNIGHT_STEPS:
            if (a := _step(k, df, dr)) is not None:
                p, n = self._type_is(a, chess.KNIGHT)
                yield [self.opp[a], *p], n
        for dirs, straight in ((ROOK_DIRS, True), (BISHOP_DIRS, False)):
            for df, dr in dirs:
                path: list[int] = []
                for d in range(1, 8):
                    if (a := _step(k, df, dr, d)) is None:
                        break
                    if d == 1:
                        p, n = self._type_is(a, chess.KING)
                        yield [self.opp[a], *p], n
                        if not straight and dr == 1:  # enemy pawns capture downwards
                            p, n = self._type_is(a, chess.PAWN)
                            yield [self.opp[a], *p], n
                    yield from self._slider(a, straight, [self.opp[a]], self._empty(path))
                    path.append(a)

    def _slider(self, sq: int, straight: bool, pos, neg):
        if straight:  # rook=100, queen=101 -> t2=1, t1=0
            yield [*pos, self.typ[2][sq]], [*neg, self.typ[1][sq]]
        else:
            for piece in (chess.BISHOP, chess.QUEEN):
                p, n = self._type_is(sq, piece)
                yield [*pos, *p], [*neg, *n]

    def _build(self) -> None:
        # 1. decode the two addresses into one-hot select lines
        for addr, onehot in ((self.frm, self.F), (self.to, self.T)):
            for s in range(64):
                self._mcx([addr[b] for b in range(6) if s >> b & 1],
                          [addr[b] for b in range(6) if not s >> b & 1], onehot[s])
        # 2. castling needs the king's start and transit squares to be unattacked
        for counter, squares in ((self.cnt_k, (4, 5)), (self.cnt_q, (4, 3))):
            for sq in squares:
                for p, n in self._attackers(sq):
                    self._count(p, n, counter)
        # 3. pseudo-legality
        self._pseudo_legal()
        # 4. play the move on the data qubits
        for s in range(64):
            self._mcx([self.F[s], self.king[s]], [], self.mk)
        for s in range(64):
            self._mcx([self.F[s], self.mk], [], self.king[s])
            self._mcx([self.T[s], self.mk], [], self.king[s])
            self._mcx([self.F[s]], [], self.own[s])
            self._mcx([self.T[s]], [], self.own[s])
            self._mcx([self.T[s], self.opp[s]], [], self.cap)
        for s in range(64):
            self._mcx([self.T[s], self.cap], [], self.opp[s])
        for f in range(8):
            self._mcx([self.is_ep, self.T[40 + f]], [], self.opp[32 + f])
        # 5. count the pieces now giving check
        for k in range(64):
            for p, n in self._attackers(k):
                self._count([self.king[k], *p], n, self.cnt)
        # 6. copy the verdict out, then run everything backwards to clean up
        body = list(self.gates)
        self._mcx([self.pseudo], self.cnt, self.flag)
        self.gates += reversed(body)

    def _pseudo_legal(self) -> None:
        for s in range(64):
            def emit(t, pos, neg, *targets):
                for target in targets or (self.pseudo,):
                    self._mcx([self.F[s], self.T[t], self.own[s], *pos], neg, target)

            for steps, piece in ((KNIGHT_STEPS, chess.KNIGHT), (ROOK_DIRS + BISHOP_DIRS, chess.KING)):
                p, n = self._type_is(s, piece)
                for df, dr in steps:
                    if (t := _step(s, df, dr)) is not None:
                        emit(t, p, [*n, self.own[t]])
            for dirs, straight in ((ROOK_DIRS, True), (BISHOP_DIRS, False)):
                for df, dr in dirs:
                    path: list[int] = []
                    for d in range(1, 8):
                        if (t := _step(s, df, dr, d)) is None:
                            break
                        for p, n in self._slider(s, straight, [], [self.own[t], *self._empty(path)]):
                            emit(t, p, n)
                        path.append(t)
            p, n = self._type_is(s, chess.PAWN)
            if 8 <= s < 56:
                emit(s + 8, p, [*n, *self._empty([s + 8])])
                if s < 16:
                    emit(s + 16, p, [*n, *self._empty([s + 8, s + 16])])
                for df in (-1, 1):
                    if (t := _step(s, df, 1)) is None:
                        continue
                    emit(t, [*p, self.opp[t]], n)
                    if 40 <= t < 48:
                        emit(t, [*p, self.ep[t % 8]], [*n, *self._empty([t])], self.pseudo, self.is_ep)
        for right, counter, t, between in ((0, self.cnt_k, 6, (5, 6)), (1, self.cnt_q, 2, (1, 2, 3))):
            self._mcx([self.F[4], self.T[t], self.castle[right]], [*self._empty(between), *counter], self.pseudo)

    # -- evaluation -------------------------------------------------------------------
    def load_position(self, board: chess.Board) -> dict[int, int]:
        """Basis state of the data qubits that encodes `board` (side to move = 'own')."""
        us, flip = board.turn, 0 if board.turn else 56
        bits = {}
        for sq, piece in board.piece_map().items():
            s = sq ^ flip
            bits[(self.own if piece.color == us else self.opp)[s]] = 1
            for b in range(3):
                if piece.piece_type >> b & 1:
                    bits[self.typ[b][s]] = 1
            if piece.piece_type == chess.KING and piece.color == us:
                bits[self.king[s]] = 1
        if board.ep_square is not None:
            bits[self.ep[board.ep_square % 8]] = 1
        if board.has_kingside_castling_rights(us):
            bits[self.castle[0]] = 1
        if board.has_queenside_castling_rights(us):
            bits[self.castle[1]] = 1
        return bits

    def simulate(self, board: chess.Board, *, check_clean: bool = True) -> int:
        """Apply the circuit to all 4096 |from>|to> basis states at once."""
        state = [0] * len(self.names)
        for q in self.load_position(board):
            state[q] = _ALL
        for q, pattern in zip([*self.frm, *self.to], _address_patterns()):
            state[q] = pattern
        before = list(state)
        for pos, neg, target in self.gates:
            acc = _ALL
            for q in pos:
                acc &= state[q]
                if not acc:
                    break
            else:
                for q in neg:
                    acc &= ~state[q]
                    if not acc:
                        break
                else:
                    state[target] ^= acc
        result, state[self.flag] = state[self.flag], 0
        if check_clean and state != before:
            raise AssertionError("oracle left garbage in its work qubits")
        return result

    def truth_table(self, board: chess.Board) -> np.ndarray:
        """Boolean [64, 64] array of legal (from, to) in real board coordinates."""
        bits = self.simulate(board).to_bytes(N_MOVES // 8, "little")
        table = np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little").reshape(64, 64).T
        if not board.turn:
            idx = np.arange(64) ^ 56
            table = table[np.ix_(idx, idx)]
        return table.astype(bool)

    def legal_moves(self, board: chess.Board) -> list[chess.Move]:
        return [make_move(board, int(f), int(t)) for f, t in zip(*np.nonzero(self.truth_table(board)))]

    # -- export -------------------------------------------------------------------------
    def stats(self) -> OracleStats:
        """Resources with temporary-AND ladders: c controls cost c-1 Toffolis, 4 T each."""
        tof = sum(max(len(p) + len(n) - 1, 0) for p, n, _ in self.gates)
        data = 64 * 6 + 8 + 2
        return OracleStats(len(self.names), 12, data, len(self.names) - 12 - data, len(self.gates), tof, 4 * tof)

    def to_qiskit(self):
        """The same circuit as a Qiskit QuantumCircuit."""
        from qiskit import QuantumCircuit, QuantumRegister
        from qiskit.circuit.library import XGate

        qc = QuantumCircuit(*(QuantumRegister(len(q), n) for n, q in self.registers.items()), name="U_rules")
        for pos, neg, target in self.gates:
            ctrl = [*pos, *neg]
            qc.append(XGate().control(len(ctrl), ctrl_state=(1 << len(pos)) - 1, annotated=True), [*ctrl, target])
        return qc


@lru_cache(maxsize=None)
def _address_patterns() -> tuple[int, ...]:
    out = []
    idx = np.arange(N_MOVES)
    for b in range(12):  # bit b of the basis index = qubit b of |from>|to>
        packed = np.packbits((idx >> b & 1).astype(np.uint8), bitorder="little")
        out.append(int.from_bytes(packed.tobytes(), "little"))
    return tuple(out)


@lru_cache(maxsize=None)
def rules_oracle() -> RulesOracle:
    return RulesOracle()


def make_move(board: chess.Board, frm: int, to: int) -> chess.Move:
    """from/to -> Move, always promoting to a queen."""
    pawn = board.piece_type_at(frm) == chess.PAWN
    return chess.Move(frm, to, chess.QUEEN if pawn and to // 8 in (0, 7) else None)


def geometric_moves(board: chess.Board) -> list[tuple[int, int]]:
    """Every (from, to) the side to move's pieces could make on an *empty* board.

    This is the domain put into superposition on small devices. It knows how pieces move
    but nothing about blockers, captures, pins or checks: rejecting those is the oracle's job.
    """
    out = []
    for sq, piece in board.piece_map().items():
        if piece.color != board.turn:
            continue
        up = 1 if piece.color else -1
        if piece.piece_type == chess.PAWN:
            steps = [(0, up), (-1, up), (1, up)] + ([(0, 2 * up)] if sq // 8 == (1 if up > 0 else 6) else [])
            targets = [_step(sq, *s) for s in steps]
        elif piece.piece_type in (chess.KNIGHT, chess.KING):
            steps = KNIGHT_STEPS if piece.piece_type == chess.KNIGHT else ROOK_DIRS + BISHOP_DIRS
            targets = [_step(sq, *s) for s in steps]
            if piece.piece_type == chess.KING and sq == (chess.E1 if up > 0 else chess.E8):
                targets += [sq + 2, sq - 2]
        else:
            dirs = (ROOK_DIRS if piece.piece_type != chess.BISHOP else ()) + (
                BISHOP_DIRS if piece.piece_type != chess.ROOK else ())
            targets = [_step(sq, *d, n) for d in dirs for n in range(1, 8)]
        out += [(sq, t) for t in targets if t is not None]
    return out


def amplified_legal_search(board: chess.Board, iterations: int | None = None) -> tuple[np.ndarray, list[float]]:
    """Exact logical simulation of Grover search for legal moves over all 4096 from/to pairs.

    U_rules returns its work qubits to |0>, so between phase kickback and the diffuser its
    action on the 12-qubit search register is exactly the diagonal of the truth table.
    Returns the final distribution [64, 64] and P(legal) after each iteration.
    """
    legal = rules_oracle().truth_table(board).ravel()
    amp = np.full(N_MOVES, N_MOVES ** -0.5)
    if iterations is None:
        iterations = int(np.pi / 4 / np.arcsin(np.sqrt(max(legal.mean(), 1 / N_MOVES))))
    history = [float((amp[legal] ** 2).sum())]
    for _ in range(iterations):
        amp[legal] *= -1
        amp = 2 * amp.mean() - amp
        history.append(float((amp[legal] ** 2).sum()))
    return (amp ** 2).reshape(64, 64), history
