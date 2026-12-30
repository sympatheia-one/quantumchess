"""The experiments of paper/minishogi.tex on a real chip, and the same ones on a simulator. Uses QPU time: read --help first.

    python scripts/shogi_hardware.py values --device ibm:ibm_fez --confirm     # about 15 s of QPU time
    python scripts/shogi_hardware.py games  --device ibm:ibm_fez --confirm     # 20 games at once, about 4 min
    python scripts/shogi_hardware.py learn  --device ibm:ibm_fez --confirm             # about 8 min
    python scripts/shogi_hardware.py games  --device sim:1@results/calibration_ibm_fez.json    # simulated, that day's error rates

Everything is resumable: state is kept in runs/, job ids are written before waiting. Results go to results/shogi_hw_<part>_<device>.json.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

from quantumshogi import selfplay as sp
from quantumshogi.engine import board_job, evaluate, open_player_device, read
from quantumshogi.learn import Trainer
from quantumshogi.match import Ledger
from quantumshogi.net import Net, checkpoints, primed
from quantumshogi.rules import Game, Position

ROOT = Path(__file__).resolve().parents[1]


def on_wait(job, status, seen=set()):
    if job not in seen:
        seen.add(job)
        print(f"  job {job} {status.lower()}", flush=True)


def opening(rng):
    """Four random moves after which a two-ply search sees no quick gain, as in selfplay.matches."""
    while True:
        g = Game()
        for _ in range(4):
            g.push(rng.choice(g.now.legal_moves))
        if g.result() is None and abs(sp.search(sp.pack(g.now), 2, -1e9, 1e9)) < 3:
            return g


def boards(n, seed=0):
    """Positions from lively games: the primed player with half of its moves random."""
    rng, net, out = random.Random(seed), primed(), []
    while len(out) < n:
        g = opening(rng)
        while g.result() is None and len(g.moves) < 60 and len(out) < n:
            moves = g.now.legal_moves
            if rng.random() < 0.15:
                out.append(g.now)
            v = [2.0 if not g.now.push(m).legal_moves else 0.0 for m in moves]
            v = -net.values([g.now.push(m) for m in moves]) + v
            g.push(rng.choice(moves) if rng.random() < 0.5 else moves[int(np.argmax(v))])
    return out


def values(a, name):
    """Measured against exact values of the same circuits; CZ gates tripled and quintupled as a noise knob."""
    net, ps = primed(), boards(a.positions)
    x = net.angles(ps)
    M, P, A = x.shape
    who, exact = np.repeat(np.arange(M), P), np.array([net.member(i).values(ps) for i in range(M)]).ravel()
    out = []
    for fold in a.folds:
        path = ROOT / f"runs/hw_values_{name}_fold{fold}_shots{a.shots}.json"
        spec = a.device + (f"+fold{fold}" if fold > 1 else "")
        led = Ledger(path) if path.exists() else Ledger.new(path, spec, budget=60.0, job_cap=60)
        if not led.state["plies"]:
            bits = led.journal(on_wait=on_wait).run([board_job(net, x.reshape(M * P, A))], a.shots)[0]
            index = bits @ (1 << np.arange(net.n))
            led.finish(dict(counts=[np.bincount(row, minlength=2 ** net.n).tolist() for row in index]))
        counts = np.array(led.state["plies"][0]["counts"])
        v = (counts * net.c[who]).sum(1) / a.shots
        e = np.sqrt(((counts * net.c[who] ** 2).sum(1) / a.shots - v ** 2) / a.shots)
        slope, shift = np.polyfit(exact, v, 1)
        board, true = v.reshape(M, P).mean(0), exact.reshape(M, P).mean(0)
        out.append(dict(fold=fold, device=led.state["device"], jobs=[c.get("job_id") for c in led.state["calls"]],
                        layout=[c.get("layout") for c in led.state["calls"]], seconds=led.state["qpu_seconds"], shots=a.shots,
                        slope=float(slope), shift=float(shift), rms=float(np.sqrt(np.mean((v - exact) ** 2))), shot_noise=float(np.sqrt(np.mean(e ** 2))),
                        correlation=float(np.corrcoef(v, exact)[0, 1]), board_correlation=float(np.corrcoef(board, true)[0, 1]),
                        exact=exact.round(5).tolist(), measured=v.round(5).tolist(), counts=led.state["plies"][0]["counts"]))
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in out[-1].items() if k not in ("exact", "measured", "counts")}, flush=True)
    return dict(positions=[p.fen for p in ps], runs=out)


def games(a, name):
    """Many games side by side: one job holds every legal move of every running game. The opponent is the two-ply search or,
    with --engine LEVEL, Fairy-Stockfish at 1000 nodes a move; its replies are not repeatable, so they are kept in the file."""
    path = ROOT / f"runs/hw_games_{name}.json"
    engine = None
    if a.engine is not None:
        from shogi_studies import Fairy
        engine = Fairy(a.engine, nodes=1000)
    if path.exists():
        led = Ledger(path)
    else:
        led, rng = Ledger.new(path, a.device, seed=a.seed, budget=a.budget, job_cap=120), random.Random(a.seed)
        starts = [opening(rng) for _ in range(a.games // 2)]
        led.state["starts"] = [[p.uci(m) for p, m in zip(g.positions, g.moves)] for g in starts for _ in (0, 1)]
        led.state["rival"], led.state["engine"], led.state["replies"] = a.rival, a.engine, {}
        led.save()
    net, s = primed(), led.state
    table = []
    for line in s["starts"]:
        g = Game()
        for m in line:
            g.push(g.now.parse(m))
        table.append(g)
    done = lambda g: g.result() is not None or len(g.moves) >= 150
    seat = lambda i: i % 2                                  # the machine moves first in even games

    def reply(i, g, r):
        if not done(g) and g.now.side != seat(i):
            if engine:
                at = f"{i}:{len(g.moves)}"
                if at not in s["replies"]:
                    s["replies"][at] = g.now.uci(engine.move(g))
                    led.save()
                g.push(g.now.parse(s["replies"][at]))
                return
            keys = np.array([sp.key(sp.pack(p)) for p in g.positions] + [0], np.uint64)
            checks, out = np.array([p.in_check for p in g.positions] + [False]), np.empty((256, 3), np.int64)
            pos = sp.pack(g.now)
            k, _ = sp.pick(pos, keys, checks, len(g.moves), out, sp.legal(pos, out), s["rival"], *sp.player(), r)
            g.push(next(m for m in g.now.legal_moves if (m.frm, m.to, int(m.promote)) == tuple(out[k])))

    def answers(chip, live, ask, measured, fixed):
        """A second job: every answer to the best few moves of each game. A move is worth what its best answer leaves."""
        first, worst, boards = {**fixed, **{(i, j): x for (i, j, _), x in zip(ask, measured)}}, {}, []
        for i in live:
            g, moves = table[i], table[i].now.legal_moves
            order = sorted(range(len(moves)), key=lambda j: -first[i, j])
            if first[i, order[0]] >= 1:
                continue
            for j in order[:a.replies]:
                if (i, j) in fixed:
                    worst[i, j] = fixed[i, j]
                    continue
                then = Game(g.positions + [g.now.push(moves[j])], g.moves + [moves[j]])
                worst[i, j] = 1.0
                for m in then.now.legal_moves:
                    p = then.now.push(m)
                    end = then.repetition(p)
                    if end is None and p.legal_moves:
                        boards.append((i, j, p))
                    else:                                    # the answer mates, or repeats
                        worst[i, j] = min(worst[i, j], -1.0 if end is None else float(end))
        v, _, _ = evaluate(net, chip, [p for _, _, p in boards], a.shots)
        for (i, j, _), x in zip(boards, v):
            worst[i, j] = min(worst[i, j], float(x))
        return [[i, j, round(x, 5)] for (i, j), x in worst.items()]

    turn = 0
    while True:
        r = [sp.seeds(1000 * s["seed"] + 100 * turn + i, 1)[0] for i in range(len(table))]
        for i, g in enumerate(table):
            reply(i, g, r[i])
        live = [i for i, g in enumerate(table) if not done(g)]
        if not live:
            break
        ask, fixed = [], {}
        for i in live:
            g = table[i]
            for j, m in enumerate(g.now.legal_moves):
                p = g.now.push(m)
                end = g.repetition(p)
                if end is None and p.legal_moves:
                    ask.append((i, j, p))
                else:
                    fixed[i, j] = 1.0 if end is None else -float(end)
        if turn < len(s["plies"]):
            measured = s["plies"][turn]["measured"]
        else:
            chip = led.journal(on_wait=on_wait)
            v, _, _ = evaluate(net, chip, [p for _, _, p in ask], a.shots)
            measured = (-v).round(5).tolist()
            second = answers(chip, live, ask, measured, fixed) if a.replies else []
            led.finish(dict(measured=measured, second=second, exact=(-net.values([p for _, _, p in ask])).round(5).tolist(), live=len(live)))
            print(f"turn {turn}: {len(live)} games, {len(ask)} boards, {s['qpu_seconds']:.0f} s of QPU time", flush=True)
        value = {**fixed, **{(i, j): x for (i, j, _), x in zip(ask, measured)}}
        looked = {}
        for i, j, x in s["plies"][turn].get("second", []):
            looked.setdefault(i, {})[j] = x
        for i in live:
            moves = table[i].now.legal_moves
            if i in looked:                                  # only the moves whose answers were measured compete
                for j in range(len(moves)):
                    value[i, j] = looked[i].get(j, -9.0)
            table[i].push(moves[int(np.argmax([value[i, j] for j in range(len(moves))]))])
        turn += 1
    points, regret, same, at = [], [], 0, 0
    for i, g in enumerate(table):
        res = g.result() or 0
        points.append(0.5 + 0.5 * (res if seat(i) == 0 else -res))
    # quality of every decision, judged by the exact values of the same circuits; replay the games to line the numbers up
    table2 = [Game(g.positions[:5], g.moves[:4]) for g in table]
    for t, ply in enumerate(s["plies"]):
        k = 0
        for i, g in enumerate(table2):
            if g.now.side != seat(i) and not done(g):
                g.push(table[i].moves[len(g.moves)])
            if done(g):
                continue
            m_val, e_val = [], []
            for m in g.now.legal_moves:
                p = g.now.push(m)
                end = g.repetition(p)
                if end is None and p.legal_moves:
                    m_val.append(ply["measured"][k]), e_val.append(ply["exact"][k])
                    k += 1
                else:
                    x = 1.0 if end is None else -float(end)
                    m_val.append(x), e_val.append(x)
            pick = int(np.argmax(m_val))
            regret.append(max(e_val) - e_val[pick])
            same += pick == int(np.argmax(e_val))
            g.push(table[i].moves[len(g.moves)])
    m, e = np.concatenate([p["measured"] for p in s["plies"]]), np.concatenate([p["exact"] for p in s["plies"]])
    pairs = np.array(points).reshape(-1, 2).mean(1)
    if engine:
        engine.say("quit")
    result = dict(device=s["device"], engine=s.get("engine"), games=len(table), points=points, score=float(np.mean(points)), ci=float(1.96 * pairs.std(ddof=1) / len(pairs) ** 0.5),
                  shots=a.shots, replies=a.replies, turns=turn, boards=len(m), decisions=len(regret), same_move=same / len(regret), regret=float(np.mean(regret)),
                  rms=float(np.sqrt(np.mean((m - e) ** 2))), correlation=float(np.corrcoef(m, e)[0, 1]), slope=float(np.polyfit(e, m, 1)[0]),
                  seconds=s["qpu_seconds"], jobs=[c.get("job_id") for c in s["calls"]],
                  copies=(s["calls"][0].get("layout") or [[0, 17]])[0][1],
                  moves=[" ".join(p.uci(x) for p, x in zip(g.positions, g.moves)) for g in table])
    print({k: v for k, v in result.items() if k not in ("moves", "jobs", "points")}, flush=True)
    return result


def learn(a, name):
    """One circuit learns on the chip from random angles, one job per update. Strength is then measured in exact simulation, over many
    games, so it shows what the training did and not how noisy the chip is. --device coin is the control."""
    path = ROOT / f"runs/hw_learn_{name}.json"
    start = list(checkpoints())[a.start]
    net = Net.load(checkpoints()[start]).member(0)
    t = Trainer(path) if path.exists() else Trainer.start(path, a.device, net, games=a.play, batch=a.batch, shots=a.shots, lr=3e-3, seed=a.seed,
                                                          budget=a.budget, job_cap=120, copies=17)
    while int(t.brain["step"]) < a.updates:
        log = t.update(on_wait=on_wait)
        if int(t.brain["step"]) % 10 == 0:
            print(f"update {int(t.brain['step'])}: {log['rows']} circuits, squared error {log['loss']:.4f}, {t.spent:.0f} s", flush=True)
    t.net.save(ROOT / f"results/shogi_hw_learned_{name}.npz")

    def against(x, who, foe):
        s, _ = sp.matches((100, sp.player(x)), (who, foe), 4000, seed=8000)
        return dict(score=float(s.mean()), ci=float(1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / 2000 ** 0.5))

    rivals = (("random", 0), ("greedy", 1), ("search 2", 2))
    calls = t.state["calls"]
    result = dict(device=t.state["device"], start=start, updates=int(t.brain["step"]), seconds=t.spent, positions=int(t.brain["seen"]),
                  shots=t.state["shots"], copies=(calls[0].get("layout") or [[0, 17]])[0][1], circuits=sum(p["rows"] for p in t.state["plies"]),
                  before={k: against(net, w, sp.player()) for k, w in rivals}, after={k: against(t.net, w, sp.player()) for k, w in rivals},
                  duel=against(t.net, 100, sp.player(net)), loss=[p["loss"] for p in t.state["plies"]], jobs=[c.get("job_id") for c in calls])
    print({k: v for k, v in result.items() if k not in ("loss", "jobs")}, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["values", "games", "learn"])
    ap.add_argument("--device", default="sim:1")
    ap.add_argument("--confirm", action="store_true", help="allow real QPU jobs")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--positions", type=int, default=64)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--rival", type=int, default=2, help="depth of the material search")
    ap.add_argument("--engine", type=int, help="play Fairy-Stockfish at this skill level instead")
    ap.add_argument("--replies", type=int, default=0, help="measure the answers to this many of the best moves in a second job")
    ap.add_argument("--play", type=int, default=32, help="learn: games played side by side")
    ap.add_argument("--batch", type=int, default=32, help="learn: gradients measured per update")
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=600)
    a = ap.parse_args()
    if a.device.startswith("ibm:") and not a.confirm:
        sys.exit("This uses QPU time; add --confirm.")
    name = re.sub(r"[^A-Za-z0-9_]", "", a.device.replace("ibm:", "").replace("results/calibration_", "").replace(".json", "")) + (f"_seed{a.seed}" if a.seed else "") + (f"_engine{a.engine}" if a.engine is not None else "") + (f"_replies{a.replies}" if a.replies else "")
    if a.part == "learn":
        name += f"_{a.play}x{a.batch}x{a.shots}x{a.updates}"
    result = globals()[a.part](a, name)
    (ROOT / f"results/shogi_hw_{a.part}_{name}.json").write_text(json.dumps(result, indent=1))
