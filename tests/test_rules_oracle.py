import random

import chess
import numpy as np
import pytest

from quantumchess.rules_oracle import amplified_legal_search, geometric_moves, rules_oracle

FENS = {
    "castling": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "pins and en passant": "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "promotion": "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "en passant exposes king": "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
    "castling through check": "r3k2r/8/8/8/8/8/6r1/R3K2R w KQkq - 0 1",
    "double check": "4k3/8/8/8/1b2r3/8/3P4/4K3 w - - 0 1",
    "start": chess.STARTING_FEN,
}


def reference(board):
    return {(m.from_square, m.to_square) for m in board.legal_moves}


@pytest.mark.parametrize("name", FENS)
def test_agrees_with_arbiter_along_random_games(name):
    rng, board = random.Random(name), chess.Board(FENS[name])
    for _ in range(40):
        got = {(int(f), int(t)) for f, t in zip(*np.nonzero(rules_oracle().truth_table(board)))}
        assert got == reference(board), board.fen()     # simulate() also asserts clean work qubits
        assert got <= set(geometric_moves(board))
        if board.is_game_over():
            break
        board.push(rng.choice(list(board.legal_moves)))


def test_oracle_is_its_own_inverse():
    gates = rules_oracle().gates
    assert gates == gates[::-1]                          # palindrome of self-inverse gates


def test_amplification_matches_grover_formula():
    board = chess.Board()
    probs, hist = amplified_legal_search(board)
    theta = np.arcsin(np.sqrt(20 / 4096))
    assert np.allclose(hist, [np.sin((2 * k + 1) * theta) ** 2 for k in range(len(hist))])
    assert hist[-1] > 0.99 and probs.sum() == pytest.approx(1)


def test_exports_to_qiskit():
    qc = rules_oracle().to_qiskit()
    assert qc.num_qubits == rules_oracle().stats().qubits and len(qc.data) == rules_oracle().stats().gates
