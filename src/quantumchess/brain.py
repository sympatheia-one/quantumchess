"""A quantum brain: position in, sampled move out.

1. value network   every candidate is scored by a 6-qubit circuit (quantum evaluation)
2. rules + value   legality (from the rules oracle) and score are loaded into amplitudes
3. knockout        slates of 2^n candidates each sample one winner; winners meet again
                   until a single slate is left, whose sample is the move

The brain never consults a list of legal moves when it answers: whatever is measured is what
it plays. If noise makes it measure an illegal move, it *attempts* an illegal move, and the
arbiter (arena.py) sends it back.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import chess
import numpy as np

from .devices import Device, open_device
from .features import feature_matrix
from .kernels import Slate, make_kernel
from .rules_oracle import geometric_moves, make_move, rules_oracle
from .value_net import load_value_net

Pair = tuple[int, int]


@dataclass
class Thought:
    """Everything one decision produced, for the arbiter, the viewer and the studies."""
    proposals: list[Pair]                 # accepted samples of the final slate, in shot order
    final: Counter                        # their histogram
    scores: dict[Pair, float]             # measured value-network logits of legal moves
    legal: set[Pair]
    rounds: int = 0
    accepted: int = 0                     # shots accepted in the final slate
    shots: int = 0
    circuit: dict = field(default_factory=dict)   # what the deciding circuit was loaded with


@dataclass
class QuantumBrain:
    device: Device | str = "ideal"
    kernel: str = "amplitude"
    slate_qubits: int = 3
    shots: int = 256                      # per slate circuit
    value_shots: int = 512                # per scored move
    votes: int = 1                        # accepted samples that vote on each slate's winner
    evaluator: str = "quantum"            # "quantum" | "exact" (noise-free scores: ablation)
    sharpness: float = 4.0                # policy = softmax(sharpness * score); 1 = as trained
    seed: int = 0
    name: str = ""
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        if isinstance(self.device, str):
            self.device = open_device(self.device, seed=self.seed)
        if self.votes < 1:
            raise ValueError("votes must be at least 1")
        self.name = self.name or f"{self.kernel} on {self.device.label}"
        self._rng = np.random.default_rng(self.seed)
        kw = dict(n=self.slate_qubits, cz_error=self.device.cz_error) if self.kernel.startswith("amplitude") else {}
        self._kernel = make_kernel(self.kernel, **kw)
        self._net = load_value_net()

    # -- quantum evaluation -------------------------------------------------------------
    def score(self, board: chess.Board, moves: list[chess.Move]) -> np.ndarray:
        x = feature_matrix(board, moves)
        if self.evaluator == "exact":
            return self._net.exact(x)
        bits, = self.device.run([(("value_net",), self._net.circuit, self._net.angles(x))], self.value_shots)
        return self._net.score_from_bits(bits)

    # -- quantum decision -----------------------------------------------------------------
    def think(self, board: chess.Board) -> Thought:
        table = rules_oracle().truth_table(board)       # partial evaluation of the rules oracle
        domain = geometric_moves(board)
        legal = [p for p in domain if table[p]]
        scores = dict(zip(legal, self.score(board, [make_move(board, *p) for p in legal])))
        logits = {p: self.sharpness * scores[p] if p in scores else -np.inf for p in domain}
        shots_before = self.device.shots_used
        # Random slot assignment: T1 decay favours |0...0>, so a sorted list would let noise
        # point at the best move and flatter the results.
        field_ = [domain[i] for i in self._rng.permutation(len(domain))]
        rounds, opening_slates = 0, []
        while True:
            rounds += 1
            size = self._kernel.size
            slates = [Slate(c := field_[i:i + size], np.array([logits[p] for p in c]))
                      for i in range(0, len(field_), size)]
            opening_slates = opening_slates or slates
            samples = self._round(slates)
            if len(slates) == 1:
                break
            winners = [self._elect(s) for s in samples if s]
            if not winners:                              # nothing survived: noise ate every slate
                samples = [[]]
                break
            field_ = [winners[i] for i in self._rng.permutation(len(winners))]
        final = samples[0]
        # show the first-round slate the answer came from: it still mixes legal and illegal moves
        shown = next((s for s in opening_slates if final and final[0] in s.entries), slates[0])
        return Thought(final, Counter(final), scores, set(legal), rounds, len(final),
                       self.device.shots_used - shots_before, self._kernel.describe(shown))

    def _round(self, slates) -> list[list[Pair]]:
        jobs = self._kernel.jobs(slates)
        live = [i for i, j in enumerate(jobs) if j is not None]
        out: list[list[Pair]] = [[] for _ in slates]
        for i, bits in zip(live, self.device.run([jobs[i] for i in live], self.shots)):
            out[i] = [slates[i].entries[j] for j in self._kernel.decode(bits[0], slates[i])]
        return out

    def _elect(self, samples: list[Pair]) -> Pair:
        return Counter(samples[: self.votes]).most_common(1)[0][0]

    def propose(self, thought: Thought):
        """Yield successive answers: each is a fresh vote over the next `votes` samples."""
        s = thought.proposals
        for i in range(0, len(s), self.votes):
            yield self._elect(s[i:i + self.votes])
