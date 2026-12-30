"""Play the featured games and write docs/replay.html (needs results/*.json from run_studies.py).

    python scripts/make_showcase.py games && python scripts/make_showcase.py page
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from quantumchess.arena import play
from quantumchess.brain import QuantumBrain
from quantumchess.devices import open_device
from quantumchess.render import html

ITALIAN = "r1bq1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P3/2NP1N2/PPP2PPP/R2Q1RK1 w - - 2 7"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
NAMES = {0: "ideal", 1: "Heron r3 noise", 10: "10× Heron noise", 30: "30× Heron noise"}
# label, kernel, (noise, seed) for White and Black, start, plies. Seeds were fixed before the games were seen.
GAMES = [
    ("Four mid-game moves", "amplitude", (1, 11), (1, 12), ITALIAN, 4),
    ("Heron vs Heron", "duel422", (1, 1), (1, 2), START, 90),
    ("Ideal vs 10× noise", "amplitude", (0, 3), (10, 4), START, 90),
    ("Ideal vs 30× noise", "amplitude", (0, 5), (30, 6), START, 90),
]
STORE = Path("results/showcase.json")


def one(spec):
    label, kernel, white, black, start, plies = spec
    side = lambda noise, seed: QuantumBrain(open_device(f"noisy:{noise}" if noise else "ideal", seed=seed), kernel,
                                            seed=seed, name=NAMES[noise])
    game = asdict(play(side(*white), side(*black), start=start, max_plies=plies, seed=white[1]))
    if start != START:                                    # an excerpt, not a finished game
        game.update(result="*", reason="excerpt")
    return {**game, "label": label}


def charts():
    load = lambda name: json.loads(Path(f"results/{name}.json").read_text())["data"]
    amp, code, pos, coin = load("amplification"), load("kernels"), load("positions"), load("controls")
    pick = lambda rows, **kw: sorted((r for r in rows if all(r[k] == v for k, v in kw.items())), key=lambda r: r["noise"])
    grover = [sorted(pick(amp, n=3, noise=x), key=lambda r: r["k"]) for x in (0, 1, 10)]
    noises = sorted({r["noise"] for r in code if r["noise"] <= 30})
    mean = lambda k, x, f: sum(r[f] for r in code if r["kernel"] == k and r["noise"] == x) / \
        sum(r["kernel"] == k and r["noise"] == x for r in code)
    one_shot, votes, enc = (pick(pos, kernel="amplitude", votes=1, evaluator="quantum"), pick(pos, kernel="amplitude", votes=15),
                            pick(pos, kernel="duel422"))
    coin_amp = next(r for r in coin if r["kernel"] == "amplitude")
    names = ("One sample", "15 votes", "Error-detected")
    series = lambda f: [{"n": n, "y": [r[f] for r in rows], "e": [r[f + "_se"] for r in rows]}
                        for n, rows in zip(names, (one_shot, votes, enc))]
    x = [f"{r['noise']:g}" for r in enc]
    err = lambda k: {"y": [mean(k, v, "error") for v in noises]}
    learn = load("learning")["curves"]
    curve = lambda lab: [sum(c) / len(c) for c in zip(*(r["win_loss"] for r in learn if r["label"] == lab))]
    seeds = sum(r["label"] == "Heron r3" for r in learn)
    return [
        {"title": "Interference finds the good move",
         "text": ["Eight candidates, one good move. Each round of interference moves probability onto it. A copy of the circuit "
                  "without coherence stays on the dashed line, however many rounds it runs.",
                  f"At Heron noise two rounds reach {grover[1][2]['p_good']:.0%}. At ten times the noise little is left.",
                  "The error-detected player settles every choice with such a step. The other player uses it only where it helps "
                  "and otherwise samples the weights it loaded."],
         "charts": [{"title": "Chance of measuring the good move", "xl": "rounds of amplification", "x": [r["k"] for r in grover[0]],
                     "max": 1, "unit": "%", "ref": 0.125, "refl": "no coherence", "refx": 0.72,
                     "s": [{"n": n, "y": [r["p_good"] for r in rows]} for n, rows in zip(("Ideal", "Heron noise", "10× noise"), grover)]}]},
        {"title": "A small code catches most errors",
         "text": ["The same four-way decision on two bare qubits and on two logical qubits of the [[4,2,2]] code. "
                  "Any single faulty gate or readout after encoding is noticed and that shot is thrown away.",
                  f"At Heron noise the error falls from {mean('duel', 1, 'error'):.2%} to {mean('duel422', 1, 'error'):.2%}, "
                  f"while {mean('duel422', 1, 'acceptance'):.0%} of shots are kept. Pokharel and Lidar measured a similar gain "
                  "with this search and code on IBM hardware (arXiv:2211.04543). These numbers are simulated."],
         "charts": [{"title": "Wrong answers per accepted shot", "xl": "noise (1 = Heron r3)", "x": [f"{v:g}" for v in noises],
                     "max": 0.4, "unit": "%", "s": [{"n": "Bare qubits", **err("duel")}, {"n": "Error-detected", **err("duel422")}]}]},
        {"title": "What noise does to the chess",
         "text": ["Without noise an illegal move has probability exactly zero, so every illegal attempt is a visible hardware fault. "
                  "The dashed line is the same program fed with coin flips instead of a quantum device.",
                  "The error-detected player is robust mainly because its circuits are short: the code's gain shows per decision, above, "
                  "but not clearly in move quality on this sample. The right-hand chart counts legal answers only."],
         "charts": [{"title": "First answer breaks the rules", "xl": "noise (1 = Heron r3)", "x": x, "max": 0.8, "unit": "%",
                     "ref": coin_amp["illegal"], "refl": "coin flips", "s": series("illegal")},
                    {"title": "Win probability given away per move", "xl": "noise (1 = Heron r3)", "x": x, "max": 0.28, "unit": "%",
                     "ref": coin_amp["win_loss"], "refl": "coin flips", "s": series("win_loss")}]},
        {"title": "Learning by looking ahead",
         "text": ["The player starts from random weights. Each round it loads its moves, the replies it expects and the outcome into one "
                  "register, keeps the shots whose flag says the line went well, and shifts its weights towards those moves. No engine teaches it.",
                  f"At Heron noise the loss per move falls from {curve('Heron r3')[0]:.0%} to {curve('Heron r3')[-1]:.1%}. With coin flips in place "
                  f"of the device it hardly learns, and without looking at the reply it stalls. Means over {seeds} starts."],
         "charts": [{"title": "Win probability given away per move", "xl": "rounds of self-teaching", "x": list(range(len(curve("Heron r3")))),
                     "max": 0.24, "unit": "%", "s": [{"n": n, "y": curve(k)} for n, k in
                                                    (("Heron noise", "Heron r3"), ("No reply", "no lookahead"), ("Coin flips", "coin flips"))]}]},
    ]


if __name__ == "__main__":
    if sys.argv[1] == "games":
        with ProcessPoolExecutor(4) as pool:
            games = list(pool.map(one, GAMES))
        for g in games:
            print(g["label"], len(g["plies"]), g["result"], g["reason"], [p["illegal"] for p in g["plies"] if p["illegal"]][:6])
        STORE.write_text(json.dumps(games, separators=(",", ":")))
    else:
        Path("docs").mkdir(exist_ok=True)
        html(json.loads(STORE.read_text()), "docs/replay.html", study=charts())
