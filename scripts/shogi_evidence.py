"""Where do the moves come from? Take the bitstrings that IBM returned for the ten games against Fairy-Stockfish and play the
games again from nothing but them; then pull parts of the quantum computer out and see what is left.

    python scripts/shogi_evidence.py fetch     # once, with the IBM account that ran the jobs: results/shogi_chip_bits.npz
    python scripts/shogi_evidence.py check     # offline: results/shogi_evidence.json
    python scripts/shogi_evidence.py page      # docs/shogi/chip.js, the data of the replay page
"""
import argparse
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantumshogi import selfplay as sp  # noqa: E402
from quantumshogi.net import primed, probabilities  # noqa: E402
from quantumshogi.rules import Game  # noqa: E402
from shogi_studies import rival, score  # noqa: E402

MATCH = ROOT / "results/shogi_hw_games_ibm_kingston_engine0.json"
BITS = ROOT / "results/shogi_chip_bits.npz"


def fetch(a):
    """Read the stored jobs back from IBM. Costs no processor time."""
    from quantumshogi.engine import open_player_device
    state = json.loads((ROOT / "runs/hw_games_ibm_kingston_engine0.json").read_text())
    dev = open_player_device(state["device"])

    def one(call):
        job, ((rows, copies),) = dev.attach(call["job_id"]), call["layout"]
        qc = job.inputs["quantum_program"].items[0].circuit
        wires = np.full(qc.num_clbits, -1)
        for x in qc.data:
            if x.operation.name == "measure":
                wires[qc.find_bit(x.clbits[0]).index] = qc.find_bit(x.qubits[0]).index
        bits = job.result()[0].data.meas.to_bool_array(order="little")                  # [settings, shots, copies * 6]
        shots = bits.shape[1]
        word = bits.reshape(len(bits), shots, copies, 6) @ (1 << np.arange(6))
        word = word.transpose(0, 2, 1).reshape(-1, shots)[:rows]
        counts = np.array([np.bincount(w, minlength=64) for w in word], np.uint16)
        return counts, wires.reshape(copies, 6), str(job.metrics()["timestamps"]["finished"])

    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(one, state["calls"]))
    np.savez_compressed(BITS, counts=np.concatenate([c for c, _, _ in out]), rows=[len(c) for c, _, _ in out],
                        wires=np.array([w for _, w, _ in out], np.uint8), jobs=[c["job_id"] for c in state["calls"]],
                        finished=[f for _, _, f in out], edges=sorted(e for e in map(tuple, dev.backend.coupling_map) if e[0] < e[1]))
    print(len(out), "jobs,", sum(len(c) for c, _, _ in out), "circuits,", BITS.stat().st_size, "bytes")


def decisions(match):
    """Every decision of the chip, in the order of the jobs: (job, game, legal moves, boards after them, rows in the job).
    Row -1 marks a move that the rules settle, by mate or repetition; `fixed` has its value."""
    games = []
    for line in match["moves"]:
        g = Game()
        for m in line.split():
            g.push(g.now.parse(m))
        games.append(g)
    at, out, turn = [4 + i % 2 for i in range(len(games))], [], 0         # four opening moves, then the first mover's turn
    while any(k < len(g.moves) for k, g in zip(at, games)):
        rows = 0
        for i, g in enumerate(games):
            k = at[i]
            if k >= len(g.moves):
                continue
            now, line = g.positions[k], Game(g.positions[:k + 1], g.moves[:k])
            row, fixed, boards = [], [], []
            for m in now.legal_moves:
                p = now.push(m)
                end = line.repetition(p)
                asked = end is None and bool(p.legal_moves)
                row.append(rows if asked else -1), fixed.append(0.0 if asked else 1.0 if end is None else -float(end)), boards.append(p)
                rows += asked
            out.append(dict(now=now, turn=turn, game=i, ply=k, moves=now.legal_moves, boards=boards, row=np.array(row), fixed=np.array(fixed), played=g.moves[k]))
            at[i] += 2
        turn += 1
    return out


def measured_every_layer(a, n, layers):
    """Bitstring probabilities when all qubits are also measured after every layer. No amplitude survives from one layer to the
    next, so this is a classical random walk with the same angles: each qubit flips with probability sin^2(angle / 2)."""
    p = np.zeros((len(a), 2 ** n))
    p[:, 0] = 1
    for layer in range(layers + 1):
        for q in range(n):
            flip = np.sin(a[:, 2 * n * layer + q] / 2)[:, None, None] ** 2
            x = p.reshape(len(a), -1, 2, 2 ** q)
            p = np.stack([(1 - flip) * x[:, :, 0] + flip * x[:, :, 1], flip * x[:, :, 0] + (1 - flip) * x[:, :, 1]], 2).reshape(p.shape)
    return p


def check(a):
    match, net, z = json.loads(MATCH.read_text()), primed(), np.load(BITS)
    ds, rng = decisions(match), np.random.default_rng(0)
    first = np.concatenate([[0], np.cumsum(z["rows"])])
    M = net.members

    def values(source):
        """What each board of each job is worth to its mover-to-be, if the circuit answered with `source` [members, boards, 64]."""
        return -np.einsum("mbk,mk->b", source / source.sum(2, keepdims=True), net.c.astype(float)) / M

    jobs = []
    for t in range(len(z["rows"])):
        asked = [b for d in ds if d["turn"] == t for b, r in zip(d["boards"], d["row"]) if r >= 0]
        real = z["counts"][first[t]:first[t + 1]].reshape(M, -1, 64).astype(float)
        assert real.shape[1] == len(asked)
        ang = net.angles(asked)
        exact = np.array([probabilities(x, net.n, net.layers) for x in ang])
        plain = np.array([probabilities(x, net.n, net.layers, False) for x in ang])
        walk = np.array([measured_every_layer(x, net.n, net.layers) for x in ang])
        coin = lambda: values(rng.multinomial(256, np.full(64, 1 / 64), size=real.shape[:2]).astype(float))
        jobs.append(dict(chip=values(real), exact=values(exact), swapped=[values(real[:, rng.permutation(len(asked))]) for _ in range(20)],
                         coin=[coin() for _ in range(20)],
                         no_cz=values(plain), walk=values(walk)))
    same = {k: [] for k in ("chip", "swapped", "coin", "no_cz", "walk")}
    replayed, by_rules, choices = 0, 0, []
    for d in ds:
        pick = lambda v: int(np.argmax(np.where(d["row"] < 0, d["fixed"], np.asarray(v)[d["row"]])))
        j = jobs[d["turn"]]
        chip, exact = pick(j["chip"]), pick(j["exact"])
        replayed += d["moves"][chip] == d["played"]
        if d["row"][chip] < 0:
            by_rules += 1                      # mate or repetition: the rules decide, whatever the circuit says
            continue
        choices.append(int((d["row"] >= 0).sum()))
        same["chip"].append(chip == exact), same["no_cz"].append(pick(j["no_cz"]) == exact), same["walk"].append(pick(j["walk"]) == exact)
        for k in ("swapped", "coin"):
            same[k].append(np.mean([pick(v) == exact for v in j[k]]))
    out = dict(decisions=len(ds), replayed=int(replayed), by_rules=by_rules, by_circuit=len(choices), circuits=int(first[-1]),
               bitstrings=int(z["counts"].sum()), mean_choices=float(np.mean(choices)), same={k: float(np.mean(v)) for k, v in same.items()},
               ci={k: float(1.96 * np.std(v) / len(v) ** 0.5) for k, v in same.items()})
    sides = {"trained circuit": dict(), "CZ gates removed": dict(kind=1), "measured after every layer": dict(shots=256, mode=1, noise=[0, 0, 0, 1, 0]),
             "coin flips for bits": dict(shots=256, mode=2)}
    out["games"] = {name: score((100, sp.player(net, **kw)), rival("search 2"), a.games // 4 if kw.get("mode") == 1 else a.games, seed=71) for name, kw in sides.items()}
    print(json.dumps(out, indent=1))
    (ROOT / "results/shogi_evidence.json").write_text(json.dumps(out, indent=1))


def page(a):
    """docs/shogi/chip.js: the ten games and every count behind them, for the replay page."""
    match, z = json.loads(MATCH.read_text()), np.load(BITS)
    first = np.concatenate([[0], np.cumsum(z["rows"])])
    ev = json.loads((ROOT / "results/shogi_evidence.json").read_text())
    ds = [dict(game=d["game"], ply=d["ply"], job=d["turn"], moves=[d["now"].uci(m) for m in d["moves"]], row=d["row"].tolist(),
               fixed=[round(float(x)) for x in d["fixed"]]) for d in decisions(match)]
    data = dict(moves=match["moves"], points=match["points"], jobs=z["jobs"].tolist(), finished=[f[:16].replace("T", " ") for f in z["finished"].tolist()],
                boards=(np.diff(first) // 4).tolist(), wires=z["wires"][0].tolist(), edges=z["edges"].tolist(), decisions=ds,
                same=ev["same"], games={k: v["score"] for k, v in ev["games"].items()}, by_circuit=ev["by_circuit"])
    assert z["counts"].max() < 256 and (z["wires"] == z["wires"][0]).all()
    out = ROOT / "docs/shogi/chip.js"
    out.write_text("const CHIP=" + json.dumps(data, separators=(",", ":")) + ";\nCHIP.counts='" + base64.b64encode(z["counts"].astype(np.uint8).tobytes()).decode() + "';\n")
    print(out.stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["fetch", "check", "page"])
    ap.add_argument("--games", type=int, default=400)
    {"fetch": fetch, "check": check, "page": page}[(a := ap.parse_args()).part](a)
