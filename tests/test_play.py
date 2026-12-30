import chess
import numpy as np
import pytest

from quantumchess.arena import MinimaxPlayer, RandomPlayer, play
from quantumchess.brain import QuantumBrain
from quantumchess.devices import MAX_QUBITS, open_device, placements, tile_circuit
from quantumchess.kernels import DuelKernel, Slate
from quantumchess.render import html, terminal
from quantumchess.value_net import load_value_net


@pytest.mark.parametrize("kernel", ["amplitude", "duel", "duel422"])
def test_ideal_brain_never_attempts_an_illegal_move(kernel):
    game = play(QuantumBrain("ideal", kernel), QuantumBrain("ideal", kernel, seed=1), max_plies=12)
    assert game.illegal_attempts(True) == game.illegal_attempts(False) == 0
    assert len(game.plies) == 12 and not any(p.forced for p in game.plies)


def test_heavy_noise_produces_illegal_attempts_and_the_arbiter_copes(tmp_path):
    seen = []
    game = play(QuantumBrain("noisy:100", "amplitude"), RandomPlayer(0), max_plies=16,
                on_ply=lambda b, p, n: seen.append(terminal(b, p, n, "w", "b")))
    assert game.illegal_attempts(True) > 0
    board = chess.Board()
    for ply in game.plies:
        board.push_uci(ply.uci)                               # raises if the arbiter let one through
    assert len(seen) == 16
    html([game], tmp_path / "g.html")
    assert "/*DATA*/null" not in (tmp_path / "g.html").read_text()
    assert "illegal attempts" in " ".join(game.pgn().split())


def test_hardware_code_path_on_a_fake_heron():
    dev, kernel = open_device("fake:FakePittsburgh"), DuelKernel(True)
    slate = Slate("abcd", np.array([0.0, 2.0, 1.0, -np.inf]))
    bits, = dev.run(kernel.jobs([slate]), 500)
    got = kernel.decode(bits[0], slate)
    assert (got == 1).mean() > 0.95 and len(got) > 400


def test_tiles_are_disjoint_calibrated_and_within_the_qubit_limit():
    dev, net = open_device("fake:FakePittsburgh"), load_value_net()
    isa = dev.compiled(("value_net",), net.circuit)
    places = placements(isa, dev.backend.target, limit=40)
    used = [q for p in places for q in p.values()]
    assert len(places) > 8 and len(used) == len(set(used)) <= MAX_QUBITS
    big = tile_circuit(isa, places)
    edges = {frozenset(e) for e in dev.backend.coupling_map.get_edges()}
    assert big.num_parameters == isa.num_parameters * len(places)
    assert all(frozenset(big.find_bit(q).index for q in i.qubits) in edges
               for i in big.data if i.operation.name == "cz")


def test_rejects_circuits_wider_than_the_device_limit():
    from qiskit import QuantumCircuit
    with pytest.raises(ValueError, match="155"):
        open_device("fake:FakePittsburgh").compiled(("big",), QuantumCircuit(156))


def test_folding_multiplies_cz_and_keeps_the_answer():
    dev, kernel = open_device("ideal+fold3"), DuelKernel()
    slate = Slate("abcd", np.array([0.0, 0, 0, 1]))
    (key, qc, params), = kernel.jobs([slate])
    assert dev.compiled(key, qc).count_ops()["cz"] == 6
    assert set(kernel.decode(dev.run([(key, qc, params)], 100)[0][0], slate)) == {3}


def test_minimax_takes_a_free_queen():
    board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    assert MinimaxPlayer(2).move(board).uci() == "e4d5"
