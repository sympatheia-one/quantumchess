"""Measurements behind paper/minishogi.tex. Each part is independent and writes results/shogi_<part>.json.

    python scripts/shogi_studies.py ladder | noise | shots | mates | replies | fairy | stream | device | openings | rules | magic
"""
import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from quantumshogi import selfplay as sp
from quantumshogi.engine import heron_noise
from quantumshogi.net import FEATURES, Net, checkpoints, features, primed, probabilities, state
from quantumshogi.rules import Game, Position

ROOT = Path(__file__).resolve().parents[1]
RIVALS = {"random": 0, "greedy": 1, "search 2": 2, "search 3": 3}


def circuit_player(net, scale=None, shots=0, who=100):
    """scale None: exact simulation; a number: Heron noise times it; "coin": no device."""
    if scale is None:
        return who, sp.player(net, shots=shots)
    if scale == "coin":
        return who, sp.player(net, shots=shots, mode=2)
    return who, sp.player(net, shots=shots, mode=1, noise=heron_noise(scale))


def rival(name):
    return RIVALS[name], sp.player()


def score(a, b, games, seed):
    """Mean score of a with a 95 % interval. Games come in pairs with the same opening and swapped colours."""
    s, plies = sp.matches(a, b, games, seed=seed)
    pairs = s.reshape(-1, 2).mean(1)
    return dict(score=float(s.mean()), ci=float(1.96 * pairs.std(ddof=1) / math.sqrt(len(pairs))), games=games,
                wins=int((s == 1).sum()), draws=int((s == 0.5).sum()), losses=int((s == 0).sum()), plies=float(plies.mean()))


def bradley_terry(names, results, anchor="random"):
    """Elo ratings that best explain all pairwise scores (half a virtual draw per pair keeps them finite)."""
    n = len(names)
    w = np.zeros((n, n))
    for (a, b), r in results.items():
        i, j = names.index(a), names.index(b)
        w[i, j] += r["score"] * r["games"] + 0.5
        w[j, i] += (1 - r["score"]) * r["games"] + 0.5
    g = np.ones(n)
    for _ in range(20000):
        g = w.sum(1) / ((w + w.T) / (g[:, None] + g[None])).sum(1)
        g /= np.exp(np.log(g).mean())
    elo = 400 * np.log10(g)
    return {name: float(e - elo[names.index(anchor)]) for name, e in zip(names, elo)}


def ladder(a):
    """Every training round against every other and against the classical rivals, noise-free."""
    players = {f"round {i}": circuit_player(Net.load(p)) for i, p in enumerate(checkpoints().values())}
    players |= {name: rival(name) for name in RIVALS}
    names, results = list(players), {}
    for i, x in enumerate(names):
        for y in names[:i]:
            if (x, y) != ("search 3", "search 2"):
                results[x, y] = score(players[x], players[y], a.games, 1000 + len(results))
                print(x, y, results[x, y]["score"], flush=True)
    return dict(positions=list(checkpoints()), elo=bradley_terry(names, results),
                pairs=[dict(a=x, b=y, **r) for (x, y), r in results.items()])


def noise(a):
    """The primed player at rising noise, 256 shots per circuit: against itself without noise, and against search."""
    net, out = primed(), []
    for k in (0, 1, 3, 10, 30, 100, "coin"):
        me = circuit_player(net, k, 256) if k else circuit_player(net, None, 256)
        row = dict(noise=k, **{name: score(me, foe, a.games, 2000) for name, foe in
                               (("itself", circuit_player(net)), ("greedy", rival("greedy")), ("search 2", rival("search 2")))})
        out.append(row)
        print(k, {n: round(r["score"], 3) for n, r in row.items() if n != "noise"}, flush=True)
    return out


def shots(a):
    net, out = primed(), []
    for s in (4, 16, 64, 256, 1024, 0):
        row = dict(shots=s, itself=score(circuit_player(net, 1, s), circuit_player(net), a.games, 3000),
                   **{"search 2": score(circuit_player(net, 1, s), rival("search 2"), a.games, 3001)})
        out.append(row)
        print(s, row["itself"]["score"], row["search 2"]["score"], flush=True)
    return out


def magic(a):
    """How far from classical shortcuts are the circuits? Clifford rounding, stabilizer Renyi entropy, entanglement."""
    net, out, r, p = primed(), {}, random.Random(4), Position()
    for name, grid in (("exact", None), ("pi/16", math.pi / 16), ("pi/8", math.pi / 8), ("pi/4", math.pi / 4), ("pi/2", math.pi / 2)):
        noise = np.array([grid or 0, 0, 0, 0, 0], float)
        me = (100, sp.player(net, mode=3 if grid else 0, noise=noise))
        out[name] = {foe: score(me, rival(foe), a.games, 7000) for foe in ("random", "greedy", "search 2")}
        print(name, {k: round(v["score"], 3) for k, v in out[name].items()}, flush=True)
    n, D = net.n, 2 ** net.n
    bits, entropy, cut = np.arange(D), [], []
    had = np.array([[(-1) ** bin(z & i).count("1") for i in range(D)] for z in range(D)])

    def renyi(psi):
        """Stabilizer 2-Renyi entropy: 0 for stabilizer states. Sums <P>^4 over all 4^n Pauli strings."""
        total = sum((abs(had @ (psi.conj() * psi[bits ^ x])) ** 4).sum() for x in bits)
        return -math.log2(total / D)

    boards = []
    while len(boards) < 30:
        if not p.legal_moves:
            p = Position()
        boards.append(p)
        p = p.push(r.choice(p.legal_moves))
    for psi in state(net.angles(boards).reshape(-1, net.n_angles), n, net.layers):
        entropy.append(renyi(psi))
        s = np.linalg.svd(psi.reshape(2 ** (n // 2), -1), compute_uv=False) ** 2
        cut.append(float(-(s * np.log2(s + 1e-30)).sum()))
    g = np.random.default_rng(0)
    haar = [renyi(v / np.linalg.norm(v)) for v in g.normal(size=(20, D)) + 1j * g.normal(size=(20, D))]
    check = renyi(state(np.round(net.angles(boards[:1])[0] / (np.pi / 2)) * np.pi / 2, n, net.layers)[0])
    result = dict(games=out, magic=float(np.mean(entropy)), magic_haar=float(np.mean(haar)), magic_clifford=float(check),
                  entanglement=float(np.mean(cut)), entanglement_max=n // 2)
    print({k: v for k, v in result.items() if k != "games"})
    return result


def forced_win(s, plies):
    """Can the side to move force mate within `plies` (odd) half-moves? Repetition ignored."""
    out = np.empty((256, 3), np.int64)
    for i in range(sp.legal(s, out)):
        if keeps_win(sp.step(s, *out[i]), plies):
            return True
    return False


def keeps_win(q, plies):
    """After my move, is the opponent mated, or mated after every reply?"""
    reply = np.empty((256, 3), np.int64)
    n = sp.legal(q, reply)
    if n == 0:
        return True
    if plies <= 1:
        return False
    return all(forced_win(sp.step(q, *reply[j]), plies - 2) for j in range(n))


def mate_positions(a):
    """Positions with a forced mate in three half-moves and none in one: (position, mating moves, number of legal moves)."""
    rng, found, looked = random.Random(5), [], 0
    out = np.empty((256, 3), np.int64)
    t = time.time()
    # Who plays the games matters: a player's own blind spots are over-represented among the mates it walked into, so the
    # positions come from a two-ply material search by default and not from any player under test. --source K takes snapshot K.
    who, args = rival("search 2") if a.source is None else circuit_player(Net.load(list(checkpoints().values())[a.source]))
    while len(found) < a.positions and time.time() - t < a.seconds:
        s, r = sp.START.copy(), sp.seeds(rng.randrange(2 ** 31), 1)[0]
        for ply in range(60):                               # positions from lively games: half the moves are random
            n = sp.legal(s, out)
            if n == 0:
                break
            if ply > 7 and not forced_win(s, 1):
                looked += 1
                good = [i for i in range(n) if keeps_win(sp.step(s, *out[i]), 3)]
                if good and len(good) < n / 4:
                    found.append((s.copy(), [tuple(out[i]) for i in good], n))
                    break
            i = rng.randrange(n)
            if rng.random() < 0.5:
                keys, checks = np.zeros(70, np.uint64), np.zeros(70, bool)
                keys[0] = 1
                i, _ = sp.pick(s, keys, checks, 0, out.copy(), n, who, *args, r)
            s = sp.step(s, *out[i])
    print(len(found), "positions out of", looked, round(time.time() - t), "s", flush=True)
    return found, looked


def mates(a):
    """Forced mates in three half-moves. A one-ply player can only find them if the circuit has learned to foresee them."""
    found, looked = mate_positions(a)
    out = np.empty((256, 3), np.int64)
    players = {f"round {i}": circuit_player(Net.load(p)) for i, p in enumerate(checkpoints().values())}
    players |= {name: rival(name) for name in RIVALS}
    hit = {}
    for name, (who, rest) in players.items():
        ok, won, mating, chosen = [], [], [], []
        for g, (s, good, n) in enumerate(found):
            r = sp.seeds(g, 1)[0]
            keys, checks, t = np.zeros(200, np.uint64), np.zeros(200, bool), s
            keys[0], result = sp.key(s), 0.5
            for ply in range(100):                          # play on against the two-ply search: is the win kept?
                n = sp.legal(t, out)
                mine = ply % 2 == 0
                if n == 0:                                  # mated
                    result = 0.0 if mine else 1.0
                    break
                i, v = sp.pick(t, keys, checks, ply, out.copy(), n, *((who, *rest) if mine else (2, *sp.player())), r)
                if ply == 0:
                    ok.append(tuple(out[i]) in good)
                    if who == 100:
                        after = np.array([sp.step(s, *m) for m in good])
                        mating.append(-sp.evaluate(after, *rest, r).min())
                        chosen.append(min(v, 1.0))
                t = sp.step(t, *out[i])
                end = sp.repetition(keys, checks, ply, t)
                keys[ply + 1], checks[ply + 1] = sp.key(t), sp.in_check(t)
                if end != 2:                                # fourth occurrence; `end` is for the side to move next
                    result = 0.5 - 0.5 * end if mine else 0.5 + 0.5 * end
                    break
            won.append(result)
        hit[name] = dict(found=float(np.mean(ok)), ci=float(1.96 * np.std(ok) / math.sqrt(len(ok))), won=float(np.mean(won)),
                         won_ci=float(1.96 * np.std(won) / math.sqrt(len(won))))
        if mating:
            hit[name] |= dict(value_mate=float(np.mean(mating)), value_chosen=float(np.mean(chosen)))
        print(name, {k: round(v, 3) for k, v in hit[name].items()}, flush=True)
    return dict(source=a.source, positions=len(found), looked=looked, chance=float(np.mean([len(g) / n for _, g, n in found])), players=hit)


def foresight(a):
    """Do the circuits see a forced mate coming? In every position we compare each mating move with each other move: how often does
    the mating move get the higher value? 0.5 is chance. Most mating moves give check, so we also compare checks with checks only."""
    found, _ = mate_positions(a)
    out, r, boards = np.empty((256, 3), np.int64), sp.seeds(0, 1)[0], []
    for s, good, n in found:
        n = sp.legal(s, out)
        after = np.array([sp.step(s, *m) for m in out[:n]])
        boards.append((after, np.array([tuple(m) in good for m in out[:n]]), np.array([bool(sp.in_check(b)) for b in after])))
    result = []
    for seen, path in checkpoints().items():
        rest, wins = circuit_player(Net.load(path))[1], dict(all=[], checks=[])
        for after, good, check in boards:
            v = -sp.evaluate(after, *rest, r)
            for name, w in (("all", np.ones(len(v), bool)), ("checks", check)):
                x, y = v[good & w], v[~good & w]
                if len(x) and len(y):
                    wins[name].append(float(((x[:, None] > y).mean() + (x[:, None] >= y).mean()) / 2))
        result.append(dict(positions=seen, **{k: dict(score=float(np.mean(v)), ci=float(1.96 * np.std(v) / len(v) ** .5), number=len(v)) for k, v in wins.items()}))
        print(result[-1], flush=True)
    return dict(snapshots=result, checking=float(np.mean([check[good].mean() for _, good, check in boards])), checking_others=float(np.mean([check[~good].mean() for _, good, check in boards])))


def replies(a):
    """Measure the answers too: two plies instead of one."""
    net, out = primed(), {}
    for name, foe in (("one ply", circuit_player(net)), ("search 2", rival("search 2")), ("search 3", rival("search 3"))):
        out[name] = score(circuit_player(net, who=200), foe, a.games, 4000)
        print(name, out[name], flush=True)
    return out


class Fairy:
    """Fairy-Stockfish, an independent engine that also checks every move we send."""

    def __init__(self, skill, nodes=None, movetime=20):
        self.p = subprocess.Popen(["/usr/games/fairy-stockfish"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.go = f"go nodes {nodes}" if nodes else f"go movetime {movetime}"
        self.say("uci", "setoption name UCI_Variant value minishogi", "setoption name Threads value 1",
                 f"setoption name Skill Level value {skill}", "isready")
        self.until("readyok")

    def say(self, *lines):
        self.p.stdin.write("\n".join(lines) + "\n")
        self.p.stdin.flush()

    def until(self, word):
        for line in self.p.stdout:
            if line.startswith(word):
                return line.split()

    def move(self, game):
        text = " ".join(p.uci(m) for p, m in zip(game.positions, game.moves))
        self.say(f"position startpos moves {text}", self.go)
        return game.now.parse(self.until("bestmove")[1])


def fairy(a):
    """An opponent we did not write: Fairy-Stockfish at beginner levels, 1000 nodes a move. The same players before, during and
    after training, with QPU noise, and looking two plies ahead. The engine draws its mistakes from the clock, so scores vary."""
    marks, out = list(checkpoints().items()), []
    exact = lambda i, who=100: (marks[i][0], who, circuit_player(Net.load(marks[i][1]), who=who)[1])
    players = {"random mover": (0, *rival("random")), "search 2": (0, *rival("search 2")), "untrained": exact(0), "early": exact(1), "half-way": exact(len(marks) // 2), "trained": exact(-1),
               "trained, Heron noise": (marks[-1][0], *circuit_player(Net.load(marks[-1][1]), 1, 256)), "trained, two plies": exact(-1, 200)}
    if a.tag:                                       # the circuits that learned on a QPU, on its simulation and on coin flips
        one = Net.load(marks[0][1]).member(0)
        players = {"before": (0, *circuit_player(one))}
        for f in sorted((ROOT / "results").glob("shogi_hw_learned_*_8x8x1024x120.npz")):
            players[f.stem[17:].removesuffix("_8x8x1024x120")] = (960, *circuit_player(Net.load(f)))
    for skill in a.skills:
        for name, (seen, who, me) in players.items():
            engine, rng, points = Fairy(skill, nodes=1000), random.Random(skill), []
            for g in range(a.games // 4 * 2):
                if g % 2 == 0:
                    start = Game()
                    while True:
                        start = Game()
                        for _ in range(4):
                            start.push(rng.choice(start.now.legal_moves))
                        if start.result() is None and abs(sp.search(sp.pack(start.now), 2, -1e9, 1e9)) < 3:
                            break
                game = Game(list(start.positions), list(start.moves))
                while (r := game.result()) is None and len(game.moves) < 150:
                    if game.now.side == g % 2:
                        keys = np.array([sp.key(sp.pack(p)) for p in game.positions] + [0], np.uint64)
                        checks = np.array([p.in_check for p in game.positions] + [False])
                        moves = np.empty((256, 3), np.int64)
                        s = sp.pack(game.now)
                        i, _ = sp.pick(s, keys, checks, len(game.moves), moves, sp.legal(s, moves), who, *me, sp.seeds(g, 1)[0])
                        text = [m for m in game.now.legal_moves if (m.frm, m.to, int(m.promote)) == tuple(moves[i])]
                        game.push(text[0])
                    else:
                        game.push(engine.move(game))
                r = r or 0
                points.append(0.5 + 0.5 * (r if g % 2 == 0 else -r))
            engine.say("quit")
            pairs = np.array(points).reshape(-1, 2).mean(1)
            out.append(dict(skill=skill, player=name, positions=seen, plies=who // 100, games=len(points), score=float(np.mean(points)),
                            ci=float(1.96 * pairs.std(ddof=1) / math.sqrt(len(pairs)))))
            print(out[-1], flush=True)
    return out


def stream(a):
    """Theorems on streams: order, small rotations, and sampling."""
    rng, net = np.random.default_rng(0), primed()
    W, c, n, L = net.W[0].astype(float), net.c[0].astype(float), net.n, net.layers
    A, boards, p, r = net.n_angles, [], Position(), random.Random(1)
    while len(boards) < 40:
        if not p.legal_moves:
            p = Position()
        boards.append(p)
        p = p.push(r.choice(p.legal_moves))

    def piecewise(rows, order):
        """Apply one rotation per piece and angle, in the given order, never adding angles classically."""
        psi = np.zeros((1, 2 ** n), complex)
        psi[0, 0] = 1
        bits = np.arange(2 ** n)
        cz = np.where([bin(i & i >> 1).count("1") % 2 for i in bits], -1.0, 1.0)
        for block in range(2 * L + 1):
            for j in order(len(rows)):
                for q in range(n):
                    t = rows[j][block * n + q] / 2
                    m = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) if block % 2 == 0 else np.diag([np.exp(-1j * t), np.exp(1j * t)])
                    psi = np.einsum("ab,xbz->xaz", m, psi.reshape(-1, 2, 2 ** q)).reshape(1, -1)
            if block % 2:
                psi = psi * cz
        return psi[0]

    order = max(abs(piecewise(W[features(b)], rng.permutation) - state(W[features(b)].sum(0), n, L)[0]).max() for b in boards[:10])

    # one gradient-descent run: the circuit for a new board as a stream of one small rotation per past experience
    W0, steps, eta = np.array(np.random.default_rng(3).uniform(-0.05, 0.05, W.shape)), 3000, 0.05
    table, past = W0.copy(), []
    for t in range(steps):
        b = boards[rng.integers(30)]
        f, da, dc = features(b), np.empty(A), np.empty(len(c))
        v = sp.value_and_gradient(table[f].sum(0), c, n, L, 0, da, dc)
        g = -eta * 2 * (v - (1.0 if len(b.legal_moves) > 14 else -1.0)) * da
        np.add.at(table, f, g)
        past.append((np.bincount(f, minlength=FEATURES), g))
    new = boards[35]
    phi = np.bincount(features(new), minlength=FEATURES)
    small = [int(phi @ x) * g for x, g in past]
    streamed = W0[features(new)].sum(0) + np.sum(small, 0)
    experience = dict(steps=steps, error=float(abs(streamed - table[features(new)].sum(0)).max()),
                      typical_rotation=float(np.median(np.abs(small))), largest_rotation=float(np.max(np.abs(small))),
                      total_rotation=float(np.sqrt(np.mean((streamed - W0[features(new)].sum(0)) ** 2))))

    # each shot sees T random draws from the stream of pieces instead of all of it
    sampled = []
    for T in (4, 16, 64, 256, 1024):
        fresh, frozen, bound = [], [], []
        for b in boards[:20]:
            rows = W[features(b)]
            m, exact = len(rows), probabilities(rows.sum(0), n, L)[0] @ c
            sigma2 = m * m * rows.var(0) / T
            draws = m / T * rng.multinomial(T, np.full(m, 1 / m), (A, 4000)).transpose(1, 0, 2)     # independent for every angle
            v = probabilities(np.einsum("sam,ma->sa", draws, rows), n, L) @ c
            fresh.append(abs(v.mean() - exact))             # every shot draws again
            frozen.append(abs(v - exact).mean())            # all shots share one draw
            bound.append(abs(c).max() * sigma2.sum() / 2)
        sampled.append(dict(draws=T, fresh=float(np.mean(fresh)), frozen=float(np.mean(frozen)), bound=float(np.mean(bound)),
                            holds=bool(np.all(np.array(fresh) <= np.array(bound) + 0.03))))
        print(sampled[-1], flush=True)
    return dict(order_error=float(order), experience=experience, sampled=sampled)


def device(a):
    """Learning on the (simulated) QPU: one job per update, measured gradients, within the yearly allowance."""
    import tempfile
    from quantumshogi.learn import Trainer
    marks = checkpoints()
    start = list(marks)[a.start]
    net = Net.load(marks[start])
    log = []

    def strength(net):
        return {name: score(circuit_player(net), rival(name), 400, 5000) for name in ("random", "greedy", "search 2")}

    with tempfile.TemporaryDirectory() as d:
        t = Trainer.start(Path(d) / "t.json", a.device, net, games=a.batch, batch=a.batch, shots=a.shots, lr=a.lr, seed=a.seed)
        t0 = time.time()
        while True:
            u = int(t.brain["step"])
            if u % 100 == 0 or t.spent >= t.state["budget"]:
                log.append(dict(update=u, seconds=t.spent, positions=int(t.brain["seen"]), **strength(t.net)))
                print(f"{time.time() - t0:5.0f} s, update {u}, QPU {t.spent:.0f} s:",
                      {k: round(v["score"], 3) for k, v in log[-1].items() if isinstance(v, dict)}, flush=True)
            if t.spent >= t.state["budget"] or u >= a.updates:
                break
            t.update(save=False)
    return dict(device=a.device, start=start, shots=a.shots, batch=a.batch, lr=a.lr, seed=a.seed, log=log)


def rules(a):
    """The reversible rules circuit against the plain rules, and the plain rules against Fairy-Stockfish's library."""
    import pyffish as ff
    from quantumshogi.oracle import move_index, rules_oracle
    from quantumshogi.rules import parse_fen
    rng, s, out = random.Random(a.seed + 11), sp.START.copy(), np.empty((256, 3), np.int64)
    unpack = lambda s: Position(tuple(int(x) for x in s[:25]), (tuple(int(x) for x in s[25:30]), tuple(int(x) for x in s[30:35])), int(s[35]))
    drops, every, t = [], [], time.time()               # positions with a mating pawn drop are rare, so collect them on purpose
    while len(drops) < a.positions // 4:
        n = sp.legal(s, out)
        if n == 0:
            s = sp.START.copy()
            continue
        if rng.random() < 0.02 and len(every) < a.positions - a.positions // 4:
            every.append(unpack(s))
        e = sp.where(s, 16)
        if s[25] and e >= 5 and s[e - 5] == 0 and not any(s[k] == 1 for k in range(e % 5, 25, 5)):
            q = sp.step(s, 25, e - 5, 0)
            if not sp.leaves_king(q) and not sp.can_answer(q):
                drops.append(unpack(s))
        s = sp.step(s, *out[rng.randrange(n)])
    print(len(every), "random positions and", len(drops), "with a mating pawn drop", round(time.time() - t), "s", flush=True)
    boards, o, wrong, extra = every + drops, rules_oracle(), 0, 0
    for i in range(0, len(boards), 32):
        for p, marked in zip(boards[i:i + 32], o.evaluate(boards[i:i + 32])):
            wrong += marked != sum(1 << move_index(m) for m in p.legal_moves)
    differ = 0
    for p in boards:
        ours, theirs = {p.uci(m) for m in p.legal_moves}, set(ff.legal_moves("minishogi", p.fen, []))
        for m in ours ^ theirs:
            fen = ff.get_fen("minishogi", p.fen, [m]) if m in theirs else ""
            if m in theirs and m.startswith("P@") and parse_fen(fen).in_check and not ff.legal_moves("minishogi", fen, []):
                extra += 1                              # a mating pawn drop, which pyffish leaves to its caller
            else:
                differ += 1
    st = o.stats()
    result = dict(positions=len(boards), answers=2048 * len(boards), wrong=int(wrong), drop_mates=len(drops), pyffish_differs=differ,
                  pyffish_mating_drops=extra, qubits=st.qubits, work=st.work_qubits, gates=st.gates, toffolis=st.toffolis, max_controls=st.max_controls)
    print(result, flush=True)
    return result


def worth(a):
    """What the weights think of each piece: how much a position gains when one piece moves from their hand to ours."""
    r, p, boards, out = random.Random(3), Position(), [], {}
    while len(boards) < 6000:
        if not p.legal_moves or r.random() < 0.01:
            p = Position()
        boards.append(p)
        p = p.push(r.choice(p.legal_moves))
    nets = {k: primed(k) for k in checkpoints()}
    for i, name in enumerate("PSGBR"):
        before = [q for q in boards if q.hands[1][i] and q.hands[0][i] < 2][:a.positions]
        after = []
        for q in before:
            ours, theirs = (list(h) for h in q.hands)
            ours[i], theirs[i] = ours[i] + 1, theirs[i] - 1
            after.append(Position(q.board, (tuple(ours), tuple(theirs)), q.side))
        gain = {k: net.values(after) - net.values(before) for k, net in nets.items()}
        out[name] = {str(k): dict(mean=float(g.mean()), ci=float(1.96 * g.std(ddof=1) / math.sqrt(len(g)))) for k, g in gain.items()}
        print(name, {k: round(v["mean"], 3) for k, v in out[name].items()}, flush=True)
    return dict(positions=a.positions, gain=out)


def openings(a):
    """Does the result hold for other openings, both colours and an even longer random start?"""
    net, out = primed(), []
    for length in (0, 2, 4, 8, 12):
        s, _ = sp.matches(circuit_player(net, 1, 256), rival("search 2"), a.games, seed=6000 + length, opening=length)
        out.append(dict(random_moves=length, score=float(s.mean()), first=float(s[::2].mean()), second=float(s[1::2].mean()),
                        ci=float(1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / math.sqrt(len(s) / 2)), games=a.games))
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["ladder", "noise", "shots", "mates", "foresight", "replies", "fairy", "stream", "device", "openings", "rules", "magic", "worth"])
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--device", default="sim:1")
    ap.add_argument("--start", type=int, default=1, help="training round to start from")
    ap.add_argument("--updates", type=int, default=10 ** 9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--shots", type=int, default=64)
    ap.add_argument("--source", type=int, help="mates: snapshot that plays the games")
    ap.add_argument("--skills", type=int, nargs="+", default=[-20, -10, 0, 5, 10, 20], help="levels of Fairy-Stockfish")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    result = globals()[a.part](a)
    (ROOT / f"results/shogi_{a.part}{a.tag and '_' + a.tag}.json").write_text(json.dumps(result, indent=1))
