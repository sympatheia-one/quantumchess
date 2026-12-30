import chess
import numpy as np
from qiskit.quantum_info import Statevector

from quantumchess.features import feature_matrix, see
from quantumchess.value_net import load_value_net


def test_circuit_matches_the_trained_simulator():
    net, x = load_value_net(), np.random.default_rng(0).uniform(-1, 1, (4, 6))
    qc = net.circuit.remove_final_measurements(inplace=False)
    z = 1 - 2 * ((np.arange(64)[:, None] >> np.arange(6)) & 1)
    got = [Statevector(qc.assign_parameters(row)).probabilities() @ z @ net.v for row in net.angles(x)]
    assert np.allclose(got, net.exact(x))


def test_prefers_mate_and_free_material():
    net = load_value_net()
    for fen, best in (("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),
                      ("rnb1kbnr/pppp1ppp/8/4p1q1/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 1", "c1g5")):
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        assert moves[int(net.exact(feature_matrix(board, moves)).argmax())].uci() == best


def test_static_exchange():
    board = chess.Board("4k3/8/3p4/4p3/8/5N2/8/4K3 w - - 0 1")
    assert see(board, chess.Move.from_uci("f3e5")) == 100 - 320
