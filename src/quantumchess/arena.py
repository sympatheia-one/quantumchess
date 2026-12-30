"""Two players, one arbiter. python-chess is the arbiter: it never helps a player."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import chess
import chess.pgn

from .brain import QuantumBrain
from .rules_oracle import make_move

PIECE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


@dataclass
class RandomPlayer:
    seed: int = 0
    name: str = "random mover"

    def __post_init__(self):
        self._rng = random.Random(self.seed)

    def move(self, board):
        return self._rng.choice(sorted(board.legal_moves, key=str))


@dataclass
class MinimaxPlayer:
    """Classical yardstick: full-width material search. depth=1 is 'grab the biggest piece'."""
    depth: int = 2
    seed: int = 0
    name: str = ""

    def __post_init__(self):
        self._rng = random.Random(self.seed)
        self.name = self.name or f"classical minimax, {self.depth}-ply"

    def move(self, board):
        moves = sorted(board.legal_moves, key=str)
        self._rng.shuffle(moves)                      # random choice among equals
        best, choice = -10 ** 6, moves[0]
        for m in moves:
            board.push(m)
            v = -self._search(board, self.depth - 1, -10 ** 6, -best)
            board.pop()
            if v > best:
                best, choice = v, m
        return choice

    def _search(self, board, depth, alpha, beta):
        if board.is_checkmate():
            return -1000 - depth
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if depth == 0:
            return sum(PIECE[p.piece_type] * (1 if p.color == board.turn else -1) for p in board.piece_map().values())
        for m in board.legal_moves:
            board.push(m)
            alpha = max(alpha, -self._search(board, depth - 1, -beta, -alpha))
            board.pop()
            if alpha >= beta:
                break
        return alpha


@dataclass
class Ply:
    san: str
    uci: str
    fen: str                       # position after the move
    illegal: list[str]             # attempts the arbiter rejected first
    forced: bool                   # arbiter had to move for the player
    candidates: list[dict] = field(default_factory=list)
    accepted: int = 0
    shots: int = 0
    circuit: dict = field(default_factory=dict)


@dataclass
class Game:
    white: str
    black: str
    start: str
    plies: list[Ply]
    result: str
    reason: str

    def illegal_attempts(self, white: bool) -> int:
        return sum(len(p.illegal) for p in self.side(white))

    def side(self, white: bool) -> list[Ply]:
        first = chess.Board(self.start).turn
        return [p for i, p in enumerate(self.plies) if ((i % 2 == 0) == first) == white]

    def pgn(self) -> str:
        g = chess.pgn.Game()
        if self.start != chess.STARTING_FEN:
            g.setup(chess.Board(self.start))
        g.headers.update(Event="Quantum chess", Site="?", White=self.white, Black=self.black, Result=self.result)
        node = g
        for p in self.plies:
            note = f"illegal attempts: {' '.join(p.illegal)}{' (arbiter moved)' if p.forced else ''}" if p.illegal else ""
            node = node.add_variation(chess.Move.from_uci(p.uci), comment=note)
        return str(g)


def quantum_move(brain: QuantumBrain, board: chess.Board, rng: random.Random, strikes: int):
    """Ask the brain until it answers legally or runs out of strikes."""
    thought, illegal = brain.think(board), []
    for pair in brain.propose(thought):
        move = make_move(board, *pair)
        if move in board.legal_moves:
            return move, thought, illegal, False
        name = chess.square_name(pair[0]) + chess.square_name(pair[1])
        if name in illegal:                       # already rejected: never offered twice
            continue
        illegal.append(name)
        if len(illegal) >= strikes:
            break
    legal = sorted((m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)), key=str)
    return rng.choice(legal), thought, illegal, True


def quantum_ply(brain: QuantumBrain, board: chess.Board, rng: random.Random, strikes: int = 3) -> tuple[chess.Move, Ply]:
    """One turn of a quantum player, with everything a replay needs (the caller fills in `fen`)."""
    move, th, illegal, forced = quantum_move(brain, board, rng, strikes)
    total, name = max(sum(th.final.values()), 1), lambda p: chess.square_name(p[0]) + chess.square_name(p[1])
    circuit = {**th.circuit, "slots": [[name(e), ok, p] for e, ok, p in th.circuit["slots"]]}
    cands = [{"move": name(p), "p": round(c / total, 4), "legal": p in th.legal} for p, c in th.final.most_common(6)]
    return move, Ply(board.san(move), move.uci(), "", illegal, forced, cands, th.accepted, th.shots, circuit)


def play(white, black, *, start: str = chess.STARTING_FEN, max_plies: int = 160, strikes: int = 3,
         seed: int = 0, on_ply=None) -> Game:
    """`strikes` rejected attempts and the arbiter plays a random legal move for the player."""
    board, rng, plies = chess.Board(start), random.Random(seed), []
    while not board.is_game_over(claim_draw=True) and len(plies) < max_plies:
        player = white if board.turn else black
        if isinstance(player, QuantumBrain):
            move, ply = quantum_ply(player, board, rng, strikes)
        else:
            move = player.move(board)
            ply = Ply(board.san(move), move.uci(), "", [], False)
        board.push(move)
        ply.fen = board.fen()
        plies.append(ply)
        if on_ply:
            on_ply(board, ply, len(plies))
    outcome = board.outcome(claim_draw=True)
    if outcome:
        result, reason = outcome.result(), outcome.termination.name.lower().replace("_", " ")
    else:
        balance = sum(PIECE[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
        result = "1-0" if balance >= 3 else "0-1" if balance <= -3 else "1/2-1/2"
        reason = f"adjudicated on material ({balance:+d}) at move limit"
    return Game(white.name, black.name, start, plies, result, reason)
