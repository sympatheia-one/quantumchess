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


def cmd_prove(a):
    """Test the paper's predictions on a device: interference and error detection, one job per noise level."""
    from .proof import report, run
    guard_hardware((a.device,), a)
    state, pending = run(a.out, a.device, a.folds, wait=not a.no_wait, job_cap=a.max_qpu_seconds)
    print(report(state))
    if pending:
        print("still pending:", ", ".join(pending), "- run the same command later")


def cmd_match(a):
    """Play against a quantum computer; stop any time and run the same command to continue."""
    from .match import BudgetSpent, Match, Pending
    if not Path(a.file).exists():
        if not a.device:
            sys.exit(f"{a.file} is new: say which machine to play with --device, e.g. --device ibm:least_busy")
        m = Match.new(a.file, a.device, human=a.human, kernel=a.kernel, shots=a.shots or 64, value_shots=a.value_shots,
                      evaluator=a.evaluator, seed=a.seed, budget=a.budget, job_cap=a.max_qpu_seconds, fen=a.fen)
    else:
        m = Match(a.file)
    s = m.state
    if a.budget_set:
        s["budget"] = a.budget
        m.save()
    guard_hardware((s["device"],), a)
    if a.retry:
        print("jobs to resubmit:", m.drop_failed())

    def show(ply, n):
        g = m.game()
        first = 1 if chess.Board(s["start"]).turn else 2
        board = m.board
        if ply.candidates:
            print(render.terminal(board, ply, n - 1 + first, g.white, g.black, color=sys.stdout.isatty()), flush=True)
        if a.html:
            render.html([g], a.html)
        if a.pgn:
            Path(a.pgn).write_text(g.pgn() + "\n")

    waiting = set()

    def on_wait(job_id, status):
        if (job_id, status) not in waiting:
            waiting.add((job_id, status))
            print(f"  job {job_id}: {status.lower()} (Ctrl-C is safe; run the same command to continue)", flush=True)

    pending_move = a.move
    try:
        while not m.board.is_game_over(claim_draw=True):
            if m.human_to_move:
                if pending_move is None and a.no_wait:
                    print("your move: add --move, e.g. --move e4")
                    return
                if pending_move is None and not s["plies"]:
                    print(m.board)
                text, pending_move = pending_move or input("your move: ").strip(), None
                try:
                    show(m.human_move(text), len(s["plies"]))
                except ValueError:
                    print(f"{text!r} is not a legal move")
                    if a.move:
                        return
            else:
                show(m.quantum_move(wait=not a.no_wait, on_wait=on_wait), len(s["plies"]))
                if s["device"].startswith("ibm:"):
                    print(f"QPU time used: {s['qpu_seconds']:.1f} of {s['budget']:.0f} s")
        print(m.game().result, m.game().reason)
    except Pending as e:
        print(f"{e}. Run the same command later.")
    except BudgetSpent as e:
        print(f"Paused: {e}. Continue with a higher --budget when your allowance renews.")
    except (KeyboardInterrupt, EOFError):
        print("\nSaved. Run the same command to continue.")
    except RuntimeError as e:
        sys.exit(str(e))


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
    p = add("prove", cmd_prove)
    p.add_argument("device")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 3])
    p.add_argument("--no-wait", action="store_true")
    p.add_argument("--out", default="results/hardware_proof.json")
    p = add("match", cmd_match)
    p.set_defaults(shots=None, value_shots=256)
    p.add_argument("file", help="the game file, e.g. runs/game1.json; created if new")
    p.add_argument("--device", help="ibm:least_busy, ibm:NAME, noisy:1 (to practise), ...")
    p.add_argument("--human", choices=("white", "black"), default="white")
    p.add_argument("--evaluator", choices=("quantum", "exact"), default="quantum",
                   help="exact: score moves in simulation, one job per move fewer")
    p.add_argument("--move", help="your move (e4, Nf3, e2e4), instead of being asked")
    p.add_argument("--no-wait", action="store_true", help="submit and leave; run again to collect")
    p.add_argument("--retry", action="store_true", help="resubmit jobs that ended in an error")
    p.add_argument("--budget", type=float, default=900, help="stop submitting after this many QPU seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--html")
    p.add_argument("--pgn")
    a = ap.parse_args(argv)
    a.budget_set = any(x.startswith("--budget") for x in (sys.argv[1:] if argv is None else argv))
    a.fn(a)


if __name__ == "__main__":
    main()
