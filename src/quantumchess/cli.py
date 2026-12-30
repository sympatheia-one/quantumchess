"""Command line: play, inspect the oracle, estimate and run on IBM hardware."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np

from . import render
from .arena import MinimaxPlayer, RandomPlayer, play
from .brain import QuantumBrain
from .devices import MAX_QUBITS, open_device
from .kernels import make_kernel


def player(spec: str, a, seed: int):
    if spec == "random":
        return RandomPlayer(seed)
    if spec.startswith("minimax"):
        return MinimaxPlayer(int(spec[7:] or 2), seed)
    device = open_device(spec, seed=seed, max_execution_time=a.max_qpu_seconds)
    return QuantumBrain(device, kernel=a.kernel, votes=a.votes, shots=a.shots, value_shots=a.value_shots,
                        slate_qubits=a.slate_qubits, seed=seed, name=spec)


def guard_hardware(specs, a):
    if any(s.startswith("ibm:") for s in specs) and not a.confirm:
        sys.exit("This would use QPU time. Check `quantumchess estimate` first, then add --confirm.")


def cmd_play(a):
    guard_hardware((a.white, a.black), a)
    white, black = player(a.white, a, a.seed), player(a.black, a, a.seed + 1)

    def show(board, ply, n):
        if not a.quiet:
            print(render.terminal(board, ply, n, white.name, black.name, color=sys.stdout.isatty()) + "\n", flush=True)

    game = play(white, black, start=a.fen, max_plies=a.max_plies, seed=a.seed, on_ply=show)
    print(f"{game.white} vs {game.black}: {game.result} ({game.reason})")
    print(f"illegal attempts: white {game.illegal_attempts(True)}, black {game.illegal_attempts(False)}")
    if a.pgn:
        Path(a.pgn).write_text(game.pgn() + "\n")
    if a.html:
        render.html([game], a.html)
        print("replay:", a.html)


def cmd_oracle(a):
    from .rules_oracle import amplified_legal_search, geometric_moves, rules_oracle
    board, oracle = chess.Board(a.fen), rules_oracle()
    got = {m.uci() for m in oracle.legal_moves(board)}
    ref = {m.uci() for m in board.legal_moves if m.promotion in (None, chess.QUEEN)}
    print(json.dumps(asdict(oracle.stats()), indent=1))
    print(f"legal moves marked: {len(got)}; agrees with python-chess: {got == ref}")
    print(f"geometric candidates: {len(geometric_moves(board))}")
    _, hist = amplified_legal_search(board)
    print("P(legal) by Grover iteration:", " ".join(f"{h:.3f}" for h in hist))
    print(f"needs {oracle.stats().qubits} logical qubits; a Heron run uses compiled slates (limit {MAX_QUBITS}).")


def cmd_estimate(a):
    """Everything a QPU run would do, without submitting anything."""
    from .rules_oracle import geometric_moves
    from .value_net import load_value_net
    dev = open_device(a.device)
    board = chess.Board(a.fen)
    kernel = make_kernel(a.kernel, **({"n": a.slate_qubits, "cz_error": dev.cz_error}
                                      if a.kernel.startswith("amplitude") else {}))
    from .kernels import Slate
    slate = Slate(list(range(kernel.size)), np.linspace(-8, 0, kernel.size))
    net = load_value_net()
    rows = [("value network", dev.cost(("value_net",), net.circuit))]
    (key, qc, _), = kernel.jobs([slate])
    rows.append((f"{a.kernel} slate", dev.cost(key, qc)))
    print(f"{'circuit':22s}{'qubits':>7s}{'CZ':>6s}{'2q depth':>10s}{'us':>8s}{'est. fidelity':>15s}")
    for name, c in rows:
        print(f"{name:22s}{c.qubits:7d}{c.cz:6d}{c.depth_2q:10d}{c.duration_us:8.2f}{c.est_fidelity:15.3f}")
    moves, domain = board.legal_moves.count(), len(geometric_moves(board))
    copies = 1
    if hasattr(dev, "_tiled"):
        copies = dev._tiled(("value_net",), net.circuit, moves)[1]
        print(f"value network tiles: {copies} copies on {copies * net.n} of {MAX_QUBITS} qubits")
    slates, rounds, left = 0, 0, domain
    while True:
        left = -(-left // kernel.size)
        slates, rounds = slates + left, rounds + 1
        if left == 1:
            break
    shots = -(-moves // copies) * a.value_shots + slates * a.shots
    print(f"per move: {moves} legal of {domain} candidates, {1 + rounds} jobs, {shots} shots, "
          f"about {shots * 2.7e-4:.0f} s QPU at 270 us/shot plus job overhead")


def cmd_hardware_study(a):
    """Noise study on a real device: the same positions at increasing CZ fold factors."""
    from .study import suite, win_prob
    guard_hardware((a.device,), a)
    rows = []
    for fold in a.folds:
        dev = open_device(a.device + (f"+fold{fold}" if fold > 1 else ""), max_execution_time=a.max_qpu_seconds)
        brain = QuantumBrain(dev, kernel=a.kernel, votes=a.votes, shots=a.shots, value_shots=a.value_shots,
                             slate_qubits=a.slate_qubits)
        for item in suite()[: a.positions]:
            th = brain.think(chess.Board(item["fen"]))
            cp, best = {m[:4]: v for m, v in item["cp"].items()}, max(item["cp"].values())
            pairs = [chess.square_name(p[0]) + chess.square_name(p[1]) for p in th.proposals]
            legal = [p for p in pairs if p in cp]
            rows.append({"device": dev.label, "fold": fold, "fen": item["fen"], "samples": len(pairs),
                         "illegal": 1 - len(legal) / len(pairs) if pairs else None,
                         "win_loss": float(np.mean([win_prob(best) - win_prob(cp[p]) for p in legal])) if legal else None})
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows, indent=1))
        part = [r for r in rows if r["fold"] == fold]
        mean = lambda k: np.mean([r[k] for r in part if r[k] is not None] or [np.nan])
        print(f"fold {fold}: illegal {mean('illegal'):.3f}  win-probability loss {mean('win_loss'):.3f}")
    print("saved", a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantumchess", description=__doc__)
    sub = ap.add_subparsers(required=True)

    def add(name, fn, **kw):
        p = sub.add_parser(name, help=(fn.__doc__ or name).splitlines()[0], **kw)
        p.set_defaults(fn=fn)
        p.add_argument("--fen", default=chess.STARTING_FEN)
        p.add_argument("--kernel", default="duel422", help="amplitude, amplitude-r2, duel, duel422, duel422v")
        p.add_argument("--votes", type=int, default=1)
        p.add_argument("--shots", type=int, default=256)
        p.add_argument("--value-shots", type=int, default=512)
        p.add_argument("--slate-qubits", type=int, default=3)
        p.add_argument("--max-qpu-seconds", type=int, default=60, help="cap per Runtime job")
        p.add_argument("--confirm", action="store_true", help="allow real QPU jobs")
        return p

    p = add("play", cmd_play)
    p.add_argument("--white", default="ideal", help="ideal, noisy:K, fake:NAME, ibm:NAME, random, minimax2")
    p.add_argument("--black", default="noisy:10")
    p.add_argument("--max-plies", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--html")
    p.add_argument("--pgn")
    add("oracle", cmd_oracle)
    p = add("estimate", cmd_estimate)
    p.add_argument("device", nargs="?", default="fake:FakePittsburgh")
    p = add("hardware-study", cmd_hardware_study)
    p.add_argument("device")
    p.add_argument("--positions", type=int, default=4)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--out", default="results/hardware.json")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
