"""The complete rules of minishogi as one reversible circuit that fits a 156-qubit QPU in width.

    U |move>|position>|0..0>|y>  =  |move>|position>|0..0>|y XOR legal>

The move is 11 qubits: from (5; values 25..29 mean "drop a piece from the hand"), to (5), promote (1). The
position is 110 qubits, 4 per square plus the enemy king's address and what is in hand, so moves and positions may
both be in superposition. Covered: all pieces, promotion, drops, two pawns on a file, pawns that could never move
again, king safety, and the ban on giving mate by dropping a pawn.

Two tricks keep it narrow. The enemy king is stored as a gold (it moves like one, plus two diagonals) and its address
is kept separately, so 16 codes per square suffice. And "is this square attacked?" always uses the same eight work
qubits, one per direction: along each direction at most one piece can attack, so XOR does the work of OR.

Every gate is an X with controls. The circuit is a permutation, so we can run it exactly on all 2048 moves of many
positions at once by treating each qubit as one long integer.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .rules import B, DIAG, G, HAND, K, ORTH, P, PB, PP, PR, PROMOTE, PS, R, S, SLIDES, STEPS, Position

N_MOVES = 2048
DIRS = (*DIAG, *ORTH)
KINDS = (P, S, G, B, R, PB, PR, K)                   # promoted pawns and silvers move like golds
ENEMY = {k: i + 1 for i, k in enumerate(KINDS[:7])}  # codes 1..7; 0 is an empty square
OWN = {k: 8 + i for i, k in enumerate(KINDS)}        # codes 8..15, so bit 3 means "mine"
MERGE = {PP: G, PS: G}


@dataclass(frozen=True)
class OracleStats:
    qubits: int
    move_qubits: int
    position_qubits: int
    work_qubits: int
    gates: int
    max_controls: int
    toffolis: int


def on_board(sq: int, d: tuple, n: int = 1) -> int | None:
    r, f = sq // 5 + n * d[0], sq % 5 + n * d[1]
    return 5 * r + f if 0 <= r < 5 and 0 <= f < 5 else None


def ray(sq: int, d: tuple):
    n = 1
    while (t := on_board(sq, d, n)) is not None:
        yield t
        n += 1


def movers(d: tuple, n: int, mine: bool):
    """Kinds that attack over distance n when the way from the attacker to the target is d on our board."""
    d = d if mine else (-d[0], -d[1])
    return [k for k in KINDS if d in SLIDES.get(k, ()) or (n == 1 and d in STEPS[k])]


class RulesOracle:
    def __init__(self) -> None:
        self.size, self.registers, self.gates = 0, {}, []        # gate: (positive controls, negative controls, target)
        r = self._reg
        self.frm, self.to, (self.promo,) = r("from", 5), r("to", 5), r("promote", 1)
        self.sq = [r(f"square{s}", 4) for s in range(25)]
        self.king, self.hand = r("enemy_king", 5), r("hand", 5)
        self.piece, self.taken, self.rays, self.count = r("piece", 4), r("taken", 4), r("rays", 8), r("count", 4)
        (self.hit,), (self.pseudo,), (self.mate,), (self.legal,) = r("hit", 1), r("pseudo", 1), r("drop_mate", 1), r("legal", 1)
        self._build()

    # -- building blocks ----------------------------------------------------------------------------
    def _reg(self, name, n):
        self.registers[name] = list(range(self.size, self.size + n))
        self.size += n
        return self.registers[name]

    def _x(self, target, *conditions):
        """Flip `target` if every condition (register, value) holds."""
        pos, neg = [], []
        for reg, value in conditions:
            for i, q in enumerate(reg):
                (pos if value >> i & 1 else neg).append(q)
        self.gates.append((tuple(pos), tuple(neg), target))

    def _empty(self, squares):
        return [(self.sq[s], 0) for s in squares]

    def _attack_rays(self, target, mine, *when):
        """rays[i] ^= [when] and [a piece of the given side attacks `target` from direction i]."""
        for i, d in enumerate(DIRS):
            path = []
            for n, a in enumerate(ray(target, d), 1):
                back = (-d[0], -d[1])
                for k in movers(back, n, mine):
                    if mine or k != K:
                        self._x(self.rays[i], *when, (self.sq[a], (OWN if mine else ENEMY)[k]), *self._empty(path))
                    elif back not in {(-x, -y) for x, y in STEPS[G]}:        # what a king does and a gold does not
                        self._x(self.rays[i], *when, (self.king, a))
                path.append(a)

    def _add(self, sign, *conditions):
        """count += sign if the conditions hold."""
        self._x(self.hit, *conditions)
        for b in reversed(range(4)):
            self._x(self.count[b], ([self.hit], 1), (self.count[:b], (1 << b) - 1 if sign > 0 else 0))
        self._x(self.hit, *conditions)

    # -- the rules ----------------------------------------------------------------------------------
    def _pseudo_moves(self):
        for s in range(25):
            for k in KINDS:
                for dirs, reach in ((STEPS[k], 1), (SLIDES.get(k, ()), 4)):
                    for d in dirs:
                        path = []
                        for n, t in enumerate(ray(s, d), 1):
                            if n > reach:
                                break
                            zone = k in PROMOTE and (t >= 20 or s >= 20)
                            promo = [([self.promo], 1)] if k == P and t >= 20 else [] if zone else [([self.promo], 0)]
                            self._x(self.pseudo, (self.frm, s), (self.to, t), *promo, (self.sq[s], OWN[k]),
                                    ([self.sq[t][3]], 0), *self._empty(path))
                            path.append(t)
        for i, k in enumerate(HAND):
            for t in range(20 if k == P else 25):
                base = [(self.frm, 25 + i), (self.to, t), ([self.promo], 0), ([self.hand[i]], 1), (self.sq[t], 0)]
                self._x(self.pseudo, *base)
                for s in range(t % 5, 25, 5) if k == P else ():              # take it back if a pawn is on this file
                    if s != t:
                        self._x(self.pseudo, *base, (self.sq[s], OWN[P]))

    def _move_piece(self):
        for b in range(4):
            for s in range(25):
                self._x(self.piece[b], (self.frm, s), ([self.sq[s][b]], 1))
                self._x(self.taken[b], (self.to, s), ([self.sq[s][b]], 1))
            for i, k in enumerate(HAND):
                if OWN[k] >> b & 1:
                    self._x(self.piece[b], (self.frm, 25 + i))
            for s in range(25):
                self._x(self.sq[s][b], (self.to, s), ([self.taken[b]], 1))
                self._x(self.sq[s][b], (self.to, s), ([self.piece[b]], 1))
                self._x(self.sq[s][b], (self.frm, s), ([self.piece[b]], 1))

    def _count_answers(self):
        """After a pawn drop in front of the enemy king: how many legal answers are there? (At most 15.)"""
        for d in DIRS:                                                       # the king steps away or takes the pawn
            block = len(self.gates)
            for e in range(5, 25):
                if (n := on_board(e, d)) is not None:
                    self._attack_rays(n, True, (self.king, e))
            rays = self.gates[block:]
            for e in range(5, 25):
                if (n := on_board(e, d)) is not None:
                    self._add(+1, (self.king, e), (self.sq[n], 0), (self.rays, 0))
                    self._add(+1, (self.king, e), ([self.sq[n][3]], 1), (self.rays, 0))
            self.gates += rays[::-1]
        for t in range(20):                                                  # another piece takes the pawn ...
            e = t + 5
            for d in DIRS:
                if d == (1, 0):
                    continue
                path = []
                for n, a in enumerate(ray(t, d), 1):
                    take = lambda k: [(self.to, t), (self.sq[a], ENEMY[k]), *self._empty(path)]
                    line = self._line(e, a)
                    for k in movers((-d[0], -d[1]), n, False):
                        if k == K:
                            continue
                        self._add(+1, *take(k))
                        if line and line != (-1, 0):                         # ... unless it is pinned to its king
                            between = [x for x in ray(e, line)]
                            i = between.index(a)
                            for m, b in enumerate(between[i + 1:], i + 2):
                                for p in movers((-line[0], -line[1]), m, True):
                                    if p in SLIDES and (-line[0], -line[1]) in SLIDES[p]:
                                        self._add(-1, *take(k), (self.sq[b], OWN[p]),
                                                  *self._empty(x for x in between[:between.index(b)] if x != a and x not in path))
                    path.append(a)

    @staticmethod
    def _line(a, b):
        return next((d for d in DIRS if b in ray(a, d)), None)

    def _build(self):
        self.blocks = {}                                 # name: (first gate, one past the last gate)
        def close(name):
            self.blocks[name] = (max((b for _, b in self.blocks.values()), default=0), len(self.gates))
        self._pseudo_moves()
        close("move possible")
        self._move_piece()
        close("make the move")
        start = len(self.gates)
        self._count_answers()
        close("count answers")
        answers = self.gates[start:]
        for t in range(20):
            self._x(self.mate, (self.frm, 25), (self.to, t), (self.king, t + 5), (self.count, 0))
        close("pawn mate")
        self.gates += answers[::-1]
        close("uncount answers")
        for k in range(25):
            self._attack_rays(k, False, (self.sq[k], OWN[K]))
        close("king attacked")
        compute = list(self.gates)
        self._x(self.legal, ([self.pseudo], 1), ([self.mate], 0), (self.rays, 0))
        close("answer")
        self.gates += compute[::-1]
        close("undo")

    # -- use ----------------------------------------------------------------------------------------
    def encode(self, p: Position) -> dict[int, int]:
        """Classical bits of the position register."""
        bits = {}
        def put(reg, value):
            bits.update((q, value >> i & 1) for i, q in enumerate(reg))
        for s, c in enumerate(p.board):
            kind = c - 10 if c > 10 else c
            kind = MERGE.get(kind, kind)
            put(self.sq[s], 0 if not c else OWN[kind] if c <= 10 else ENEMY[G if kind == K else kind])
        put(self.king, p.board.index(K + 10))
        put(self.hand, sum((n > 0) << i for i, n in enumerate(p.hands[0])))
        return bits

    def evaluate(self, positions) -> list[int]:
        """Run the gate list on every move of every position. Returns, per position, a 2048-bit integer of legal
        moves (bit = from + 32 to + 1024 promote); raises if a single qubit other than the output changed."""
        n = len(positions)
        full = (1 << N_MOVES * n) - 1
        wires = [0] * self.size
        for i, q in enumerate((*self.frm, *self.to, self.promo)):            # all moves in superposition
            block = ((1 << (1 << i)) - 1) << (1 << i)
            width = 2 << i
            while width < N_MOVES * n:
                block |= block << width
                width *= 2
            wires[q] = block & full
        every = (1 << N_MOVES) - 1
        for j, p in enumerate(positions):
            for q, bit in self.encode(p).items():
                if bit:
                    wires[q] |= every << N_MOVES * j
        before = list(wires)
        for pos, neg, target in self.gates:
            fire = full
            for q in pos:
                fire &= wires[q]
            for q in neg:
                fire &= ~wires[q]
            wires[target] ^= fire
        out, wires[self.legal] = wires[self.legal], 0
        if wires != before:
            raise AssertionError("work qubits were not returned to zero")
        return [out >> N_MOVES * j & every for j in range(n)]

    def stats(self) -> OracleStats:
        controls = [len(p) + len(n) for p, n, _ in self.gates]
        position = 100 + 5 + 5
        return OracleStats(self.size, 11, position, self.size - 11 - position - 1, len(self.gates), max(controls),
                           sum(max(0, 2 * c - 3) if c > 2 else c == 2 for c in controls))

    def to_qiskit(self):
        from qiskit import QuantumCircuit, QuantumRegister
        from qiskit.circuit.library import XGate
        qc = QuantumCircuit(*(QuantumRegister(len(q), name) for name, q in self.registers.items()), name="minishogi_rules")
        for pos, neg, target in self.gates:
            qs = [*neg, *pos]
            gate = XGate().control(len(qs), ctrl_state=((1 << len(pos)) - 1) << len(neg)) if qs else XGate()
            qc.append(gate, [*qs, target])
        return qc


def move_index(m) -> int:
    return m.frm + 32 * m.to + 1024 * m.promote


@lru_cache(maxsize=1)
def rules_oracle() -> RulesOracle:
    return RulesOracle()
