"""Four consecutive mid-game moves and the circuits that chose them. Writes results/evolution.json."""
import json

import chess

from quantumchess.arena import play
from quantumchess.brain import QuantumBrain
from quantumchess.devices import open_device

START = "r1bq1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P3/2NP1N2/PPP2PPP/R2Q1RK1 w - - 2 7"     # Italian, move 7

if __name__ == "__main__":
    white = QuantumBrain(open_device("noisy:1", seed=11), "amplitude", seed=11, name="Heron r3 noise")
    black = QuantumBrain(open_device("noisy:1", seed=12), "amplitude", seed=12, name="Heron r3 noise")
    game = play(white, black, start=START, max_plies=4, seed=0)
    dev = white.device
    circuits = {str(key): {"cz": dev.cost(key, None).cz, "qubits": dev.cost(key, None).qubits}
                for key in dev._compiled}
    rows, fen = [], START
    for p in game.plies:
        rows.append({"before": fen, "san": p.san, "uci": p.uci, "illegal": p.illegal, "circuit": p.circuit,
                     "candidates": p.candidates, "legal_moves": chess.Board(fen).legal_moves.count()})
        fen = p.fen
        print(p.san, p.illegal, "k =", p.circuit["k"], [round(a, 2) for a in p.circuit["angles"]])
        print("   ", [(m, ok, q) for m, ok, q in p.circuit["slots"]])
    with open("results/evolution.json", "w") as fh:
        json.dump({"plies": rows, "compiled_templates": circuits}, fh, indent=1)
    print(circuits)
