"""Play minishogi against a quantum circuit that taught itself, and let it learn on the machine."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import rules
from .match import BudgetSpent, Pending, ShogiMatch
from .net import Net, checkpoints, primed

HELP = "moves: b1b2, promote with +, as in a4a5+, drop with @, as in P@c3"


def show(p: rules.Position, flip: bool = False) -> str:
    """The board; capitals belong to the first player, + marks promoted pieces."""
    b, hands = p.absolute()
    files = range(4, -1, -1) if flip else range(5)
    text = lambda h, up: " ".join((rules.LETTERS[k] if up else rules.LETTERS[k].lower()) * n for k, n in zip(rules.HAND, h) if n) or "-"
    rows = [f"      in hand: {text(hands[1], False)}"]
    for r in (range(5) if flip else range(4, -1, -1)):
        row = f"  {r + 1} "
        for f in files:
            c = b[5 * r + f]
            kind = c - 10 if c > 10 else c
            letter = "." if not c else rules.LETTERS[kind].lower() if c > 10 else rules.LETTERS[kind]
            row += ("+" if kind > rules.K else " ") + letter + " "
        rows.append(row)
    rows.append("     " + "  ".join("abcde"[f] for f in files))
    rows.append(f"      in hand: {text(hands[0], True)}")
    return "\n".join(rows)


def explain(thought, top: int = 5) -> str:
    lines = [f"  {thought.circuits} circuits measured; value for the machine, from -1 (lost) to 1 (won):"]
    for x in thought.scored[:top]:
        bar = "#" * round((x.value + 1) * 15)
        lines.append(f"    {x.move:6s} {x.value:+.2f} ± {x.error:.2f}  {bar}")
    return "\n".join(lines)


def guard(device: str, a) -> None:
    if device.startswith("ibm:") and not a.confirm:
        sys.exit("This would use QPU time. Check `quantumshogi estimate --device ...` first, then add --confirm.")


def waiter():
    seen = set()

    def on_wait(job, status):
        if (job, status) not in seen:
            seen.add((job, status))
            print(f"  job {job}: {status.lower()} (Ctrl-C is safe; run the same command to continue)", flush=True)
    return on_wait


def cmd_play(a):
    """Play against it. Stop any time; the same command continues."""
    if Path(a.file).exists():
        m = ShogiMatch(a.file)
        if a.device and a.device != m.state["device"] and m.state["device"].split(":")[0] != "ibm":
            sys.exit(f"{a.file} is a game on {m.state['device']}; choose another file for a new game")
    else:
        m = ShogiMatch.new(a.file, a.device or "sim:1", human=a.human, shots=a.shots, replies=a.replies, primed_on=a.primed_on,
                           weights=a.weights, seed=a.seed, budget=a.budget or 900.0, job_cap=a.job_cap)
    s = m.state
    guard(s["device"], a)
    if a.budget:
        s["budget"] = a.budget
        m.save()
    if a.retry:
        print("jobs to resubmit:", m.drop_failed())
    flip, text, on_wait = s["human"] == "second", a.move, waiter()
    trained = s["weights"] or f"{s['primed_on']:,} self-play positions"
    print(f"You are the {s['human']} player ({'small' if flip else 'capital'} letters). Opponent: {trained}, on {s['device']}.\n{HELP}\n")
    print(show(m.game.now, flip))
    try:
        while (result := m.game.result()) is None:
            if m.human_to_move:
                if text is None and a.no_wait:
                    print("your move: add --move")
                    return
                word, text = text or input("your move: "), None
                try:
                    m.human_move(word)
                except ValueError as e:
                    now = m.game.now
                    print(f"{e}. Legal: {' '.join(sorted(now.uci(x) for x in now.legal_moves))}")
                    if a.move:
                        return
            else:
                before = m.game.now
                thought = m.quantum_move(wait=not a.no_wait, on_wait=on_wait)
                print(f"\nit plays {before.uci(thought.move)}\n{explain(thought)}\n{show(m.game.now, flip)}")
                if s["device"].startswith("ibm:"):
                    print(f"  QPU time used: {s['qpu_seconds']:.1f} of {s['budget']:.0f} s")
        you = result == (1 if s["human"] == "first" else -1)
        print("\nYou win." if you else "\nThe quantum player wins.")
    except Pending as e:
        print(f"{e}. Run the same command later.")
    except BudgetSpent as e:
        print(f"Paused: {e}. Continue with a higher --budget.")
    except (KeyboardInterrupt, EOFError):
        print("\nSaved. Run the same command to continue.")
    except RuntimeError as e:
        sys.exit(str(e))


def cmd_learn(a):
    """Self-play training on the device, one job per update. Resumable."""
    from .learn import Trainer
    if Path(a.file).exists():
        t = Trainer(a.file)
    else:
        net = Net.load(a.weights) if a.weights else primed(a.primed_on)
        t = Trainer.start(a.file, a.device or "sim:1", net, games=a.games, batch=a.batch, shots=a.shots, seed=a.seed,
                          budget=a.budget or 10800.0, job_cap=a.job_cap)
    guard(t.state["device"], a)
    if a.budget:
        t.state["budget"] = a.budget
    if a.retry:
        print("jobs to resubmit:", t.drop_failed())
    on_wait = waiter()
    try:
        for _ in range(a.updates):
            log = t.update(wait=not a.no_wait, on_wait=on_wait)
            loss = "first job, only play" if log["loss"] is None else f"squared error {log['loss']:.4f}"
            print(f"update {int(t.brain['step'])}: {log['rows']} circuits, {loss}, {t.spent:.0f} s of QPU time so far", flush=True)
    except (Pending, BudgetSpent) as e:
        print(f"{e}. Run the same command later.")
    except KeyboardInterrupt:
        print("\nSaved. Run the same command to continue.")
    except RuntimeError as e:
        sys.exit(str(e))
    if a.out:
        t.net.save(a.out)
        print("weights:", a.out, "- play against them with: quantumshogi play NEWFILE --weights", a.out)


def cmd_estimate(a):
    """Circuit sizes and QPU time, without submitting anything."""
    from .engine import board_job, open_player_device
    from .learn import estimate, metered_seconds
    net, dev = primed(), open_player_device(a.device)
    key, qc, _ = board_job(net, None)
    c = dev.cost(key, qc)
    print(f"board circuit: {c.qubits} qubits, {c.cz} CZ, two-qubit depth {c.depth_2q}, {c.duration_us:.2f} us, "
          f"estimated fidelity {c.est_fidelity:.3f}")
    copies = dev._tiled(key, qc, 140)[1] if hasattr(dev, "_tiled") else 19
    print(f"copies side by side: {copies} ({6 * copies} qubits)")
    move = metered_seconds(35 * net.members, a.shots, copies)
    print(f"one move: 1 job, {35 * net.members} circuits x {a.shots} shots, about {move:.1f} s; a 30-move game about {30 * move / 60:.1f} min")
    rows, s = estimate(net, 32, 32, 64, copies)
    print(f"one training update: 1 job, {rows} circuits x 64 shots, about {s:.0f} s; 180 min buy about {int(10800 / s)} updates")


def cmd_oracle(a):
    """Run the reversible rules circuit on a position and compare with the plain rules."""
    from .oracle import move_index, rules_oracle
    o, p = rules_oracle(), rules.parse_fen(a.fen) if a.fen else rules.Position()
    marked = o.evaluate([p])[0]
    print(o.stats())
    print(show(p))
    print("moves marked legal:", bin(marked).count("1"), "of 2048; same as the plain rules:",
          marked == sum(1 << move_index(m) for m in p.legal_moves))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantumshogi", description=__doc__)
    sub = ap.add_subparsers(required=True)

    def add(name, fn, shots):
        p = sub.add_parser(name, help=fn.__doc__.splitlines()[0], description=fn.__doc__)
        p.set_defaults(fn=fn)
        p.add_argument("--device", help="sim:1 (default), sim:0 (no noise), sim:10, noisy:1, ibm:least_busy, ibm:NAME")
        p.add_argument("--shots", type=int, default=shots)
        return p

    def run(p, file):
        p.add_argument("file", nargs="?", default=file, help="everything is kept here; created if new")
        p.add_argument("--primed-on", type=int, help=f"training round, by positions seen: {', '.join(map(str, checkpoints()))}")
        p.add_argument("--weights", help="weights written by `learn --out`")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--budget", type=float, help="stop submitting after this many QPU seconds")
        p.add_argument("--job-cap", type=int, default=120, help="limit per job, in seconds")
        p.add_argument("--no-wait", action="store_true", help="submit and leave; run again to collect")
        p.add_argument("--retry", action="store_true", help="resubmit jobs that ended in an error")
        p.add_argument("--confirm", action="store_true", help="allow real QPU jobs")

    p = add("play", cmd_play, 256)
    run(p, "runs/shogi.json")
    p.add_argument("--human", choices=("first", "second"), default="first")
    p.add_argument("--replies", type=int, default=0, help="also measure all answers to this many best moves (a second job)")
    p.add_argument("--move", help="your move, instead of being asked; " + HELP)
    p = add("learn", cmd_learn, 64)
    run(p, "runs/shogi_training.json")
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--games", type=int, default=32)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", help="write the weights here afterwards")
    p = add("estimate", cmd_estimate, 256)
    p.set_defaults(device="fake:FakePittsburgh")
    p = add("oracle", cmd_oracle, 0)
    p.add_argument("--fen")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
