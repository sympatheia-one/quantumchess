"""Six classical features per move, each in [-1, 1]: the data that gets loaded into qubits."""
from __future__ import annotations

import chess
import numpy as np

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000}
NAMES = ("material", "own_safety", "threat", "placement", "mobility", "king_pressure")
N_FEATURES = len(NAMES)
_CENTRE = np.array([3 - max(abs(f - 3.5), abs(r - 3.5)) + 0.5 for r in range(8) for f in range(8)])


def see(board: chess.Board, move: chess.Move) -> int:
    """Static exchange evaluation of a capture (swap algorithm, x-rays included)."""
    to, us = move.to_square, board.turn
    victim = board.piece_type_at(to) or (chess.PAWN if board.is_en_passant(move) else None)
    gains = [VALUE[victim] if victim else 0]
    occupied = board.occupied & ~chess.BB_SQUARES[move.from_square]
    on_square = VALUE[board.piece_type_at(move.from_square)]
    side = not us
    while True:
        attackers = board.attackers_mask(side, to, occupied) & occupied
        if not attackers:
            break
        sq = min(chess.scan_forward(attackers), key=lambda s: VALUE[board.piece_type_at(s)])
        if board.piece_type_at(sq) == chess.KING and board.attackers_mask(not side, to, occupied) & occupied:
            break
        gains.append(on_square - gains[-1])
        on_square = VALUE[board.piece_type_at(sq)]
        occupied &= ~chess.BB_SQUARES[sq]
        side = not side
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = -max(-gains[i - 1], gains[i])
    return gains[0]


def _best_capture(board: chess.Board) -> int:
    best = 0
    for m in board.generate_legal_captures():
        best = max(best, see(board, m) + (800 if m.promotion == chess.QUEEN else 0))
    return best


def _placement(board: chess.Board, sq: int, piece: int, color: bool) -> float:
    rank = chess.square_rank(sq) if color else 7 - chess.square_rank(sq)
    c = _CENTRE[sq]
    if piece == chess.PAWN:
        return 8 * (rank - 1) + (6 * c if chess.square_file(sq) in (3, 4) else 0)
    if piece == chess.KNIGHT:
        return 14 * c
    if piece == chess.BISHOP:
        return 7 * c + (8 if rank else 0)
    if piece == chess.ROOK:
        return 15 if rank == 6 else 0
    if piece == chess.QUEEN:
        return 3 * c
    endgame = len(board.piece_map()) <= 10
    return 12 * c if endgame else -14 * rank - 6 * c


def _king_ring(board: chess.Board, attacker: bool) -> int:
    """Squares around the enemy king that `attacker` controls (cf. king-ring domination)."""
    ring = chess.BB_KING_ATTACKS[board.king(not attacker)]
    return sum(bool(board.attackers_mask(attacker, s)) for s in chess.scan_forward(ring))


def move_features(board: chess.Board, move: chess.Move) -> np.ndarray:
    us = board.turn
    piece = board.piece_type_at(move.from_square)
    captured = board.piece_type_at(move.to_square) or (chess.PAWN if board.is_en_passant(move) else None)
    gain = (VALUE[captured] if captured else 0) + (800 if move.promotion else 0)
    placement = _placement(board, move.to_square, piece, us) - _placement(board, move.from_square, piece, us)
    if board.is_castling(move):
        placement += 50
    after = board.copy(stack=4)
    after.push(move)
    if after.is_checkmate():
        return np.ones(N_FEATURES)
    if after.is_stalemate() or after.is_insufficient_material() or after.is_repetition(2):
        balance = sum(VALUE[p.piece_type] * (1 if p.color == us else -1) for p in board.piece_map().values())
        return np.array([-np.tanh(balance / 300), 0, 0, 0, 0, 0])
    loss = _best_capture(after)
    replies = list(after.legal_moves)
    if any(_mates(after, m) for m in replies if after.gives_check(m)):
        loss = 2000
    threat, mobility = 0, 0
    if not after.is_check():
        after.push(chess.Move.null())
        threat = _best_capture(after)
        mobility = after.legal_moves.count() - len(replies)
        after.pop()
    else:
        mobility = 25 - len(replies)
    pressure = _king_ring(after, us) - _king_ring(after, not us) + (2 if after.is_check() else 0)
    raw = (np.tanh(gain / 400), 1 - 2 * np.tanh(loss / 400), np.tanh(threat / 400),
           np.tanh(placement / 50), np.tanh(mobility / 25), np.tanh(pressure / 5))
    return np.array(raw)


def _mates(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


def feature_matrix(board: chess.Board, moves) -> np.ndarray:
    return np.array([move_features(board, m) for m in moves]).reshape(len(moves), N_FEATURES)
