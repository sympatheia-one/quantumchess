"""Turn results/*.json into figures and LaTeX macros, so no number is typed by hand.

    python scripts/make_paper.py && (cd paper && pdflatex paper && pdflatex paper)
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import chess
import matplotlib.pyplot as plt
import numpy as np

from quantumchess.kernels import DuelKernel
from quantumchess.value_net import load_value_net

R, OUT = Path("results"), Path("paper/figures")
BLUE, ORANGE, AQUA, INK, SOFT, RULE = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True,
                     "grid.color": RULE, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5, "pdf.fonttype": 42})
MACROS = {}


def load(name):
    return json.loads((R / f"{name}.json").read_text())["data"]


def macro(name, value):
    MACROS[name] = re.sub(r"(?<![-\w.])([+-]\d+\.\d+)", r"\\ensuremath{\1}", str(value))


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def line(ax, x, y, err=None, **kw):
    ax.errorbar(range(len(x)), y, yerr=err, marker="o", capsize=0, elinewidth=1, **kw)
    ax.set_xticks(range(len(x)), [f"{v:g}" for v in x])


def amplification():
    data = load("amplification")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, n in zip(axes, (3, 4)):
        for noise, c, lab in ((0, INK, "ideal"), (1, BLUE, "Heron r3"), (3, ORANGE, "3× Heron r3"), (10, AQUA, "10× Heron r3")):
            rows = sorted((r for r in data if r["n"] == n and r["noise"] == noise), key=lambda r: r["k"])
            line(ax, [r["k"] for r in rows], [r["p_good"] for r in rows], color=c, label=lab)
        ax.axhline(2 ** -n, color=SOFT, ls="--", lw=1)
        ax.text(3.45, 2 ** -n, "no\ncoherence", ha="left", va="center", color=SOFT, fontsize=7.5)
        ax.set(title=f"{2 ** n} candidates, 1 good", xlabel="Grover iterations", ylim=(0, 1.02))
    axes[0].set_ylabel("P(good move)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1))
    fig.subplots_adjust(wspace=0.42)
    save(fig, "amplification")
    pick = lambda n, x, k: next(r for r in data if (r["n"], r["noise"], r["k"]) == (n, x, k))
    macro("ampHeronThree", pct(pick(3, 1, 2)["p_good"]))
    macro("ampIdealThree", pct(pick(3, 0, 2)["p_good"]))
    macro("ampHeronFour", pct(pick(4, 1, 2)["p_good"]))
    macro("ampHeronFourThree", pct(pick(4, 1, 3)["p_good"]))
    macro("ampFactor", f"{pick(3, 1, 2)['p_good'] * 8:.1f}")
    macro("ampCZ", pick(3, 1, 2)["cz"])


def code():
    data, claims = load("kernels"), json.loads((R / "claims.json").read_text())
    noises = sorted({r["noise"] for r in data if r["noise"] <= 30})
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    mean = {}
    for k, c, lab in (("duel", ORANGE, "2 bare qubits"), ("duel422", BLUE, "[[4,2,2]] code")):
        for x in noises:
            rows = [r for r in data if r["kernel"] == k and r["noise"] == x]
            mean[k, x] = (np.mean([r["error"] for r in rows]), np.sqrt(sum(r["error_se"] ** 2 for r in rows)) / len(rows),
                          np.mean([r["acceptance"] for r in rows]))
        line(ax, noises, [mean[k, x][0] for x in noises], [mean[k, x][1] for x in noises], color=c, label=lab)
        pred = {r["noise"]: r["predicted"] for r in claims["first_order_prediction"]["rows"] if r["kernel"] == k}
        ax.plot([noises.index(x) for x in pred], list(pred.values()), "x", color=INK, ms=7, mew=1.2, zorder=5,
                label="predicted, no fit" if k == "duel422" else None)
    ax.set_yscale("log")
    ax.set(xlabel="noise scale (1 = Heron r3)", ylabel="error per accepted sample")
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "code")
    macro("duelErr", pct(mean["duel", 1][0], 2))
    macro("codeErr", pct(mean["duel422", 1][0], 2))
    macro("codeGain", f"{mean['duel', 1][0] / mean['duel422', 1][0]:.1f}")
    macro("codeAccept", pct(mean["duel422", 1][2]))
    macro("codeGainThirty", f"{mean['duel', 30][0] / mean['duel422', 30][0]:.1f}")
    for r in claims["first_order_prediction"]["rows"]:
        tag = {"duel": "Duel", "duel422": "Code"}[r["kernel"]] + {0.3: "Low", 1.0: "One"}[r["noise"]]
        macro("pred" + tag, pct(r["predicted"], 3))
        macro("sim" + tag, f"{100 * r['simulated']:.3f} $\\pm$ {100 * r['se']:.3f}\\%")
    o = claims["oracle_correct_and_clean"]
    for k, v in (("oraclePositions", o["positions"]), ("oracleAnswers", o["answers_checked"]), ("oracleChecks", o["check"]),
                 ("oracleEP", o["en_passant"]), ("oracleCastling", o["castling"]), ("oraclePromotion", o["promotion"]),
                 ("singleFaults", claims["code_detects_single_faults"]["single_faults_checked"])):
        macro(k, f"{v:,}")
    b = [r for r in claims["illegal_bound"]["rows"]]
    macro("boundCases", len(b))


def play_quality():
    pos, coin, base = load("positions"), load("controls"), load("baseline")
    get = lambda **kw: sorted((r for r in pos if all(r[k] == v for k, v in kw.items())), key=lambda r: r["noise"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    series = (("amplitude, 1 sample", ORANGE, dict(kernel="amplitude", votes=1, evaluator="quantum")),
              ("bare duels", AQUA, dict(kernel="duel")),
              ("[[4,2,2]] duels", BLUE, dict(kernel="duel422")))
    for lab, c, q in series:
        rows = get(**q)
        for ax, f in zip(axes, ("win_loss", "illegal")):
            line(ax, [r["noise"] for r in rows], [r[f] for r in rows], [r[f + "_se"] for r in rows], color=c, label=lab)
    for ax, f, title in zip(axes, ("win_loss", "illegal"), ("Win probability given away per move", "First answer illegal")):
        level = next(r for r in coin if r["kernel"] == "amplitude")[f]
        ax.axhline(level, color=SOFT, ls="--", lw=1)
        ax.text(0, level * 0.97, "coin flips", va="top", color=SOFT, fontsize=7.5)
        ax.set(title=title, xlabel="noise scale (1 = Heron r3)")
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    save(fig, "play")
    rows = []
    for lab, _, q in (*series, ("amplitude, 15 votes", None, dict(kernel="amplitude", votes=15)),
                      ("amplitude, exact scores", None, dict(kernel="amplitude", votes=1, evaluator="exact"))):
        for r in get(**q):
            if r["noise"] in (0, 1, 10, 30):
                rows.append(f"{lab.replace('[[', '{[[').replace(']]', ']]}')} & {r['noise']:g} & {pct(r['illegal'])} & "
                            f"{r['cp_loss']:.0f} $\\pm$ {r['cp_loss_se']:.0f} & {r['win_loss']:.3f} $\\pm$ {r['win_loss_se']:.3f} & {pct(r['blunder'], 0)} \\\\")
        rows.append("\\addlinespace")
    for r in coin:
        rows.append(f"coin flips, {'amplitude' if r['kernel'] == 'amplitude' else 'duels'} & -- & {pct(r['illegal'])} & {r['cp_loss']:.0f} $\\pm$ {r['cp_loss_se']:.0f} & "
                    f"{r['win_loss']:.3f} $\\pm$ {r['win_loss_se']:.3f} & {pct(r['blunder'], 0)} \\\\")
    Path("paper/table_play.tex").write_text("\n".join(rows) + "\n")
    c = next(r for r in coin if r["kernel"] == "duel422")
    code = {r["noise"]: r for r in get(kernel="duel422")}
    amp = {r["noise"]: r for r in get(kernel="amplitude", votes=1, evaluator="quantum")}
    z = lambda a, b: (b["win_loss"] - a["win_loss"]) / np.hypot(a["win_loss_se"], b["win_loss_se"])
    paired = load("paired")
    for k, tag in (("amplitude", "amp"), ("duel422", "code")):
        grid = {n: np.array([r["win_loss"] for r in sorted(paired, key=lambda r: r["seed"])
                             if r["kernel"] == k and r["noise"] == n], float) for n in (0, 1)}
        per_position = np.nanmean(grid[1], 0) - np.nanmean(grid[0], 0)       # one number per position
        boot = np.random.default_rng(0).choice(per_position, (20000, len(per_position))).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        macro(tag + "HeronDiff", f"{per_position.mean():+.3f}")
        macro(tag + "HeronCI", f"[{lo:+.3f}, {hi:+.3f}]")
        macro(tag + "PairZero", f"{np.nanmean(grid[0]):.3f}")
        macro(tag + "PairOne", f"{np.nanmean(grid[1]):.3f}")
    bare = {r["noise"]: r for r in get(kernel="duel")}
    vote = {r["noise"]: r for r in get(kernel="amplitude", votes=15)}
    macro("bareWinThirty", f"{bare[30]['win_loss']:.3f}")
    macro("codeWinThirty", f"{code[30]['win_loss']:.3f}")
    macro("bareIllegalTen", pct(bare[10]["illegal"]))
    macro("bareIllegalThirty", pct(bare[30]["illegal"]))
    macro("voteIllegalTen", pct(vote[10]["illegal"]))
    macro("voteIllegalThirty", pct(vote[30]["illegal"]))
    macro("coinGap", f"{c['win_loss'] - code[0]['win_loss']:.3f}")
    macro("zCoinHeron", f"{z(code[1], c):.0f}")
    macro("zCoinTen", f"{z(code[10], c):.0f}")
    macro("zAmpTen", f"{z(amp[0], amp[10]):.1f}")
    for k, v in (("ampIllegalTen", amp[10]["illegal"]), ("ampIllegalThirty", amp[30]["illegal"]), ("ampIllegalOne", amp[1]["illegal"]),
                 ("ampIllegalZero", amp[0]["illegal"]), ("codeIllegalTen", code[10]["illegal"]), ("codeIllegalOne", code[1]["illegal"]),
                 ("codeIllegalThirty", code[30]["illegal"])):
        macro(k, pct(v))
    macro("codeWinOne", f"{code[1]['win_loss']:.3f}")
    macro("codeWinZero", f"{code[0]['win_loss']:.3f}")
    macro("coinWin", f"{c['win_loss']:.3f}")
    macro("coinIllegal", pct(next(r for r in coin if r['kernel'] == 'amplitude')["illegal"], 0))
    macro("posN", code[1]["n"])
    macro("coinIllegalDuel", pct(c["illegal"], 0))
    use = next(r for r in load("usage") if r["noise"] == 1)
    macro("usageOne", pct(use["amplified"] / use["circuits"], 0))
    macro("randomCP", f"{base['random_legal_cp_loss']:.0f}")
    macro("argmaxCP", f"{base['exact_argmax_cp_loss']:.0f}")


def games():
    def score(rows):
        s = np.array([r["score"] for r in rows])
        if s.min() == s.max():                      # the bootstrap collapses here: exact binomial bound instead
            slack = 1 - 0.025 ** (1 / len(s))
            return s.mean(), max(0, s.mean() - slack), min(1, s.mean() + slack), len(s)
        boot = np.random.default_rng(0).choice(s, (10000, len(s))).mean(1)
        return s.mean(), *np.quantile(boot, [0.025, 0.975]), len(s)
    g, lines = load("games"), []
    for k, lab in (("amplitude", "amplitude, 1 sample"), ("duel422", "{[[4,2,2]]} duels")):
        for n in sorted({r["noise"] for r in g}):
            fresh = [r for r in load("rematch") if r["kernel"] == k and r["noise"] == n]
            rows = fresh or [r for r in g if r["kernel"] == k and r["noise"] == n]   # never pooled: the first batch prompted the second
            if fresh:
                macro("gFirst" + {0: "Zero", 1: "One", 10: "Ten"}[n],
                      pct(score([r for r in g if r["kernel"] == k and r["noise"] == n])[0], 0))
            m, lo, hi, cnt = score(rows)
            ill = sum(r["illegal_attempts"] for r in rows) / sum(r["moves"] for r in rows)
            lines.append(f"{lab} & {n:g} & {cnt} & {pct(m, 0)} & [{pct(lo, 0)}, {pct(hi, 0)}] & {ill:.2f} \\\\")
            macro({"amplitude": "gAmp", "duel422": "gCode"}[k] + {0: "Zero", 1: "One", 10: "Ten", 30: "Thirty"}[n], pct(m, 0))
        lines.append("\\addlinespace")
    Path("paper/table_games.tex").write_text("\n".join(lines[:-1]) + "\n")
    lines, attr = [], load("generality")["attribution"]
    for who, src in (("quantum, Heron noise", None), ("classical argmax", "argmax"), ("coin flips", "coin")):
        for f, lab in (("random", "random legal mover"), ("minimax1", "1-ply material search"), ("minimax2", "2-ply material search")):
            rows = [r for r in (attr if src else load("opponents")) if r["foe"] == f and (src is None or r["hero"] == src)]
            m, lo, hi, cnt = score(rows)
            w, dr = sum(r["score"] == 1 for r in rows), sum(r["score"] == 0.5 for r in rows)
            lines.append(f"{who} & {lab} & {cnt} & {w}/{dr}/{cnt - w - dr} & {pct(m, 0)} & [{pct(lo, 0)}, {pct(hi, 0)}] \\\\")
            if src is None and f == "minimax2":
                macro("vsTwo", pct(m, 0))
        lines.append("\\addlinespace")
    Path("paper/table_opponents.tex").write_text("\n".join(lines[:-1]) + "\n")


def generality():
    """Which findings hold outside the case they were found in."""
    g = load("generality")
    names = dict(FakeTorino="ROne", FakeMarrakesh="RTwo", FakePittsburgh="RThree")
    lines = []
    for n in (2, 3, 4, 5):
        for M in (1, 2):
            if n == 2 and M == 2:                    # sin^2(theta) = 1/2 is a fixed point: nothing to amplify
                continue
            cells = []
            for snap, tag in names.items():
                b = max((r for r in g["scaling"] if (r["snapshot"], r["n"], r["M"]) == (snap, n, M)), key=lambda r: r["p_good"])
                cells.append(f"{pct(b['p_good'], 0)} ({b['k']})")
                if (n, M) == (5, 1):
                    macro("scale" + tag, f"{b['p_good'] / b['incoherent']:.1f}")
            lines.append(f"{2 ** n} & {M} & {pct(M / 2 ** n)} & " + " & ".join(cells) + " \\\\")
    Path("paper/table_scale.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for n in (2, 3, 4, 5, 6):
        a, b = (next(r for r in g["size"] if (r["n"], r["k"]) == (n, k)) for k in (0, 1))
        lines.append(f"{2 ** n} & {n + 1} & {a['cz']} & {pct(a['policy_error'])} & {b['cz']} & {pct(b['policy_error'])} & {b['fidelity']:.2f} \\\\")
    Path("paper/table_size.tex").write_text("\n".join(lines) + "\n")
    real = {r["k"]: r for r in g["real_slates"] if r["noise"] == 1}
    for k, t in ((0, "Zero"), (1, "One")):
        macro("realAcc" + t, pct(real[k]["acceptance"], 0))
        macro("realErr" + t, pct(real[k]["policy_error"]))
    for x, t in ((1, "One"), (3, "Three")):
        v = {k: np.array([r["win_loss"] for r in g["play_ablation"] if r["noise"] == x and r["k"] == k], float) for k in ("auto", "off")}
        d = np.nanmean(v["auto"], 0) - np.nanmean(v["off"], 0)
        lo, hi = np.quantile(np.random.default_rng(0).choice(d, (20000, len(d))).mean(1), [0.025, 0.975])
        macro("abl" + t, f"{d.mean():+.3f}")
        macro("abl" + t + "CI", f"[{lo:+.3f}, {hi:+.3f}]")
    for i, t in ((2, "Three"), (3, "Four")):
        macro("shuffle" + t, pct(g["shuffles"][i]["one_sided"], 0))
    ang = g["angle_information"][0]
    macro("angleSlate", f"$-${abs(ang['rank_corr_with_slate']):.2f}")
    macro("anglePosition", f"$-${abs(ang['rank_corr_with_position']):.2f}")
    macro("angleSlates", f"{ang['slates']:,}")
    macro("dephPolicy", pct(g["dephased_graded"][0]["policy_error_dephased"]))
    for snap, tag in names.items():
        e = {k: np.mean([r["error"] for r in g["code_gain"] if r["kernel"] == k and r["snapshot"] == snap]) for k in ("duel", "duel422")}
        macro("codeGain" + tag, f"{e['duel'] / e['duel422']:.1f}")


def learning():
    d = load("learning")
    base = json.loads((R / "training.json").read_text())
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for lab, c, name in (("Heron r3", BLUE, "Heron r3 noise"), ("10x Heron r3", AQUA, "10× Heron r3 noise"),
                         ("no lookahead", ORANGE, "ideal, replies ignored"), ("coin flips", INK, "coin flips")):
        a = np.array([r["win_loss"] for r in d["curves"] if r["label"] == lab])
        ax.plot(a.mean(0), color=c, label=name)
        ax.fill_between(range(a.shape[1]), a.min(0), a.max(0), color=c, alpha=0.13, lw=0)
    for y, t in ((base["random"][0], "random legal move"), (base["qnn"][0], "trained on Stockfish")):
        ax.axhline(y, color=SOFT, ls="--", lw=1)
        ax.text(16.2, y, t, va="center", fontsize=7.5, color=SOFT)
    ax.set(xlabel="rounds of self-teaching", ylabel="win probability lost", ylim=(0, 0.3), xlim=(0, 16))
    ax.legend(fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.22))
    save(fig, "learning")
    for lab, tag in (("ideal", "Ideal"), ("Heron r3", "Heron"), ("10x Heron r3", "Ten"), ("no lookahead", "Greedy"), ("coin flips", "Coin")):
        a = np.array([r["win_loss"] for r in d["curves"] if r["label"] == lab])
        macro("learn" + tag, f"{a[:, -1].mean():.3f}")
        macro("learn" + tag + "Range", f"{a[:, -1].min():.3f}--{a[:, -1].max():.3f}")
        macro("learnStart", f"{a[:, 0].mean():.3f}")
    macro("learnTeacher", f"{base['qnn'][0]:.3f}")
    macro("learnRandom", f"{base['random'][0]:.3f}")
    macro("learnSeeds", len(a))
    macro("learnShots", f"{next(r['shots'] for r in d['curves'] if r['label'] == 'Heron r3') / 1e6:.2f}")
    for f, t in (("random", "Random"), ("minimax1", "One"), ("minimax2", "Two")):
        g = [r["score"] for r in d["games"] if r["foe"] == f]
        macro("taught" + t, f"{sum(x == 1 for x in g)}/{sum(x == .5 for x in g)}/{sum(x == 0 for x in g)}")
    p = {r["device"]: r for r in d["play"]}
    macro("aheadDiff", f"{p['noisy:1']['with'] - p['noisy:1']['without']:+.3f}")
    macro("aheadCI", "[{:+.3f}, {:+.3f}]".format(*p["noisy:1"]["ci"]))
    macro("aheadN", p["noisy:1"]["n"])
    noisy = json.loads((R / "claims.json").read_text())["improvement_survives_noise"]["rows"]
    for x, t in ((1, "One"), (10, "Ten")):
        rows = [r for r in noisy if r["noise"] == x]
        macro("impr" + t, f"{sum(r['improved_of_12'] for r in rows)} of {12 * len(rows)}")
        macro("imprSure" + t, sum(r["promised"] for r in rows))
    fake = json.loads((R / "proof_fake_pittsburgh.json").read_text())["results"]["1"]
    macro("fakeAmp", pct(fake["interference, k=2"]["right"] / fake["interference, k=2"]["shots"]))
    for k, t in (("bare duel, k=1", "Duel"), ("encoded duel, k=1", "Code")):
        macro("fake" + t, pct(1 - fake[k]["right"] / fake[k]["accepted"], 2))


def training():
    t = json.loads((R / "training.json").read_text())
    rows = []
    for k, lab in (("qnn", "quantum circuit"), ("qnn_no_entanglement", "same, no entangling gates"), ("mlp", "small neural network"),
                   ("linear", "linear model"), ("random", "random legal move")):
        w, cp, top = t[k]
        rows.append(f"{lab} & {t.get(k + '_params', '--')} & {w:.4f} & {cp:.0f} & {pct(top)} \\\\")
    Path("paper/table_training.tex").write_text("\n".join(rows) + "\n")


def evolution():
    """Boards, stored weights and rotation angles for four consecutive moves."""
    e = json.loads((R / "evolution.json").read_text())["plies"]
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.7), gridspec_kw={"height_ratios": [1.25, 1.0, 0.8], "hspace": 0.3, "wspace": 0.42})
    glyph = dict(zip("pnbrqk", "♟♞♝♜♛♚"))
    for j, p in enumerate(e):
        ax, board = axes[0, j], chess.Board(p["before"])
        ax.imshow(np.indices((8, 8)).sum(0) % 2, cmap=matplotlib.colors.ListedColormap(["#dfe9e4", "#6f9f9b"]), extent=(0, 8, 0, 8))
        for sq, pc in board.piece_map().items():
            ax.text(sq % 8 + .5, sq // 8 + .44, glyph[pc.symbol().lower()], ha="center", va="center", fontsize=12.5, family="DejaVu Sans",
                    color="white" if pc.color else "#17201f",
                    path_effects=[matplotlib.patheffects.withStroke(linewidth=1.3, foreground="#17201f" if pc.color else "#dfe9e4")])
        a, b = chess.parse_square(p["uci"][:2]), chess.parse_square(p["uci"][2:4])
        ax.annotate("", (b % 8 + .5, b // 8 + .5), (a % 8 + .5, a // 8 + .5), arrowprops=dict(arrowstyle="-|>", color="#d32f3f", lw=2))
        ax.set(xticks=[], yticks=[], title=f"{7 + j // 2}{'.' if j % 2 == 0 else '...'} {p['san']}")
        ax.grid(False)
        ax = axes[1, j]
        slots = p["circuit"]["slots"]
        ax.barh(range(8), [s[2] for s in slots], color=BLUE, height=0.62)
        ax.set_yticks(range(8), [s[0] for s in slots], fontsize=7)
        for i, s in enumerate(slots):
            ax.get_yticklabels()[i].set_color(INK if s[1] else "#d32f3f")
            if not s[1]:
                ax.text(0.03, i, "illegal", va="center", fontsize=6.5, color="#d32f3f")
        ax.set(xlim=(0, 1.05), ylim=(7.6, -0.6), xticks=[0, 0.5, 1])
        ax.grid(axis="y", visible=False)
        ax = axes[2, j]
        ang = p["circuit"]["angles"]
        ax.bar(range(8), ang, color=[BLUE if v >= 0 else ORANGE for v in ang], width=0.66)
        ax.axhline(0, color=SOFT, lw=0.8)
        ax.set(ylim=(-0.75, 1.1), xticks=range(8), xticklabels=range(1, 9))
        ax.set_xlabel(f"rotation number   ($k={p['circuit']['k']}$)", fontsize=7.5)
        ax.grid(axis="x", visible=False)
    axes[1, 0].set_ylabel("stored weight $p_m$")
    axes[2, 0].set_ylabel("angle (rad)")
    save(fig, "evolution")


def circuits():
    style = {"name": "bw", "fontsize": 10, "subfontsize": 7}
    net = load_value_net()
    qc = net.circuit.remove_final_measurements(inplace=False)
    fig = qc.draw("mpl", style=style, fold=-1, scale=0.55)
    save(fig, "circuit_value")
    fig = DuelKernel(True).circuit(2).draw("mpl", style=style, fold=-1, scale=0.6)
    save(fig, "circuit_code")
    # the amplitude kernel, with the angles loaded for the last of the four moves
    from quantumchess.kernels import AmplitudeKernel
    e = json.loads((R / "evolution.json").read_text())["plies"]
    qc = AmplitudeKernel(n=3, iterations=0).circuit(0).assign_parameters(e[1]["circuit"]["angles"])
    save(qc.draw("mpl", style=style, fold=-1, scale=0.6), "circuit_amplitude")


if __name__ == "__main__":
    import matplotlib.patheffects  # noqa: F401
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (training, evolution, circuits, amplification, code, play_quality, games, generality, learning):
        try:
            fn()
            print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("missing", fn.__name__, e.filename)
    Path("paper/numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in MACROS.items()))
