"""Figures and every measured number of paper/minishogi.tex, from results/shogi_*.json.

    python scripts/shogi_paper.py && (cd paper && pdflatex minishogi && pdflatex minishogi)

With --draft, results that do not exist yet are marked as pending instead of stopping the program.
"""
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle, Wedge

from quantumchess.devices import calibration
from quantumshogi.engine import heron_noise
from quantumshogi.learn import estimate, metered_seconds
from quantumshogi.net import Net, checkpoints, features, primed
from quantumshogi.oracle import B, ENEMY, K, OWN, R as ROOK, rules_oracle
from quantumshogi.rules import LETTERS, Game, Move, Position
from quantumshogi import selfplay as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
R, OUT = ROOT / "results", ROOT / "paper/figures"
BLUE, ORANGE, AQUA, INK, SOFT, RULE = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True, "grid.color": RULE,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.8,
                     "lines.markersize": 5, "pdf.fonttype": 42, "axes.titlesize": 9, "axes.titlelocation": "left"})
MACROS, DRAFT = {}, "--draft" in sys.argv
LEARN = "8x8x1024x120"                                      # games, gradients, shots, updates of the training on a QPU
PENDING = r"\pending{}"
load = lambda name: json.loads((R / f"shogi_{name}.json").read_text())


def macro(name, value):
    MACROS[name] = str(value).replace(",", "{,}") if re.fullmatch(r"[\d,]+", str(value)) else str(value)


pct = lambda x, d=0: f"{100 * x:.{d}f}\\%"
short = lambda n: "0" if n == 0 else f"{n / 1e3:.0f}k" if n < 1e6 else f"{n / 1e6:.1f}M"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def middle_game():
    g = Game()
    for m in ("d1c2", "b5c4", "c1d2", "d5d4"):
        g.push(g.now.parse(m))
    return g.now


def overview_figure():
    """Who does what: the path of one move, and the way back when it learns."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.set(xlim=(0, 100), ylim=(0, 40)), ax.axis("off")
    for x, w, colour, name in ((0, 38.5, "#f3f3f3", "host computer"), (40, 23, "#e3effc", "QPU"), (64.5, 35.5, "#f3f3f3", "host computer")):
        ax.add_patch(Rectangle((x, 14.5), w, 25, fc=colour, lw=0))
        ax.text(x + 1.2, 37.6, name, color=SOFT, fontsize=8, va="center", weight="bold")

    def box(x, w, title, text, y=17, h=17.5, ec=SOFT):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=ec, lw=1))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=7.4, weight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 4.2) / 2, text, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.4)

    box(1.2, 15.6, "1  List moves", "all legal moves,\nabout 35 per\nposition")
    box(20.6, 16.6, "2  Sum angles", "one row of table\n$W$ per piece;\nsum: 42 angles")
    box(41.6, 19.8, "3  Run the circuit", "six qubits, 42 rotation\nangles, measurement;\n256 shots")
    box(66, 15.6, "4  Average", "score of each\nbitstring: table $c$;\nmean = value")
    box(85, 13.8, "5  Select", "move with the\nlowest value for\nthe opponent")
    go = lambda a, b, **k: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=4,head_width=2.2", color=k.pop("color", INK), lw=1.3, shrinkA=0, shrinkB=0, **k))
    for a, b in ((16.8, 20.6), (37.2, 41.6), (61.4, 66), (81.6, 85)):
        go((a + .3, 25.7), (b - .3, 25.7))
    box(20.6, 61, "Parameters: tables $W$ and $c$, stored on the host", "Training: the value of the best move is the target for the preceding position.\nMeasured gradients update $W$ and $c$.", y=1, h=10.5, ec=ORANGE)
    go((24.6, 11.8), (24.6, 16.7), color=ORANGE), go((70, 11.8), (70, 16.7), color=ORANGE), go((78, 16.7), (78, 11.8), color=ORANGE)
    ax.text(25.6, 13.1, "$W$", fontsize=7.5, color=INK, va="center"), ax.text(71, 13.1, "$c$", fontsize=7.5, color=INK, va="center")
    ax.text(79, 13.1, "values", fontsize=7.5, color=INK, va="center")
    save(fig, "shogi_overview")


def weights_figure():
    """The weights themselves: the thirteen rows behind one board, the scores of the bitstrings, and what they amount to."""
    from matplotlib.colors import LinearSegmentedColormap
    net, start, p, worth = primed(), primed(0), middle_game(), load("worth")
    W, rows = net.W[0].astype(float), features(p)
    names = [f"{LETTERS[c if c < 11 else c - 10]} {'abcde'[s % 5]}{s // 5 + 1}, {'ours' if c < 11 else 'theirs'}" for s, c in enumerate(p.board) if c]
    names += ["in hand"] * (12 - len(names)) + ["always on"]
    fig = plt.figure(figsize=(6.8, 3.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.3)
    ax, side = fig.add_subplot(grid[0]), grid[1].subgridspec(2, 1, hspace=0.72)
    table = np.vstack([W[rows], np.full(42, np.nan), W[rows].sum(0)])
    cmap = LinearSegmentedColormap.from_list("d", [ORANGE, "#f4f4f4", BLUE])
    im = ax.imshow(table, cmap=cmap, vmin=-2, vmax=2, aspect="auto", interpolation="nearest")
    ax.set_yticks([*range(13), 14], [*names, "sum = angles"], fontsize=7.2, color=INK), ax.set_xticks([0, 11, 23, 35, 41], [1, 12, 24, 36, 42])
    ax.set(title="a  thirteen rows of $W$ for one position", xlabel="angle number"), ax.grid(False), ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    bar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.17, aspect=40, shrink=0.8)
    bar.set_label("radians (saturated beyond 2)", fontsize=7.5), bar.outline.set_visible(False), bar.ax.tick_params(labelsize=7, length=0)
    bx = fig.add_subplot(side[0])
    order = np.argsort(net.c[0])
    bx.bar(range(64), net.c[0][order], width=0.8, color=BLUE)
    bx.plot(range(64), start.c[0][order], ".", ms=2.5, color=SOFT)
    bx.set(title="b  scores $c$ of the 64 bitstrings", ylim=(-1.05, 1.05), yticks=(-1, 0, 1), xlabel="bars: trained; dots: initial")
    bx.set_xticks([])
    cx = fig.add_subplot(side[1])
    last, first = str(max(checkpoints())), "0"
    kinds = [("P", "pawn"), ("S", "silver"), ("B", "bishop"), ("G", "gold"), ("R", "rook")]
    gain = [worth["gain"][k][last]["mean"] for k, _ in kinds]
    cx.bar(range(5), gain, yerr=[worth["gain"][k][last]["ci"] for k, _ in kinds], width=0.62, color=BLUE, error_kw=dict(lw=1, ecolor=INK))
    cx.plot(range(5), [worth["gain"][k][first]["mean"] for k, _ in kinds], ".", ms=4, color=SOFT)
    cx.set_xticks(range(5), [n for _, n in kinds], fontsize=7, color=INK), cx.grid(axis="x", visible=False)
    cx.set(title="c  learned piece values", ylim=(-0.03, 0.5))
    save(fig, "shogi_weights")
    used = (np.abs(W - start.W[0]) > 1e-6).any(1)
    macro("wUsed", f"{int(used.sum()):,}"), macro("wRms", f"{W[used].std():.2f}"), macro("wStart", f"{start.W[0][:-1].std():.2f}")
    macro("wFileKb", f"{max(checkpoints().items())[1].stat().st_size / 1024:.0f}"), macro("wAll", f"{net.W.size + net.c.size:,}")
    assert gain == sorted(gain) and all(abs(worth["gain"][k][first]["mean"]) < 0.02 for k, _ in kinds)
    for (k, n), g in zip(kinds, gain):
        macro("worth" + n.capitalize(), f"{g:.2f}")
    macro("worthN", worth["positions"])


def circuit_figure():
    net, p = primed(), middle_game()
    rows, W, piece = features(p), net.W[0], 12                  # the bishop on c2
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw=dict(width_ratios=[1, 2.1], wspace=0.08))
    for a in (ax, bx):
        a.axis("off")
        a.set_aspect("equal")
    order = 0
    for s, c in enumerate(p.board):
        r, f = divmod(s, 5)
        ax.add_patch(Rectangle((f, r), 1, 1, fc="white", ec=SOFT, lw=0.8))
        if not c:
            continue
        order += 1
        if LETTERS[c if c < 11 else c - 10] == "B" and c < 11:
            chosen = W[rows[order - 1]]
            ax.add_patch(plt.Circle((f + 0.5, r + 0.5), 0.48, fill=False, ec=ORANGE, lw=1.6))
        up = 1 if c < 11 else -1
        shape = np.array([[0, .36], [.27, .2], [.33, -.34], [-.33, -.34], [-.27, .2]]) * [1, up] + [f + .5, r + .5]
        ax.add_patch(Polygon(shape, fc="#f3f3f3" if c < 11 else "#cfcfcf", ec=INK, lw=0.8))
        ax.text(f + .5, r + .5 - .03 * up, LETTERS[c if c < 11 else c - 10], ha="center", va="center", rotation=0 if c < 11 else 180, fontsize=9)
    ax.set(xlim=(-0.1, 5.1), ylim=(-0.5, 5.1))
    ax.text(2.5, -0.35, "side to move: light pieces", ha="center", va="center", color=SOFT, fontsize=7.5)
    total = W[rows].sum(0)
    for q in range(6):
        y = 5 - q
        bx.plot([-0.7, 9.6], [y, y], color=SOFT, lw=0.8, zorder=0)
        bx.text(-0.95, y, f"$q_{q}$", ha="center", va="center")
        bx.add_patch(Rectangle((9.6, y - .3), .75, .6, fc="white", ec=SOFT, lw=0.8))
        bx.add_patch(matplotlib.patches.Arc((9.97, y - .12), .45, .4, theta1=0, theta2=180, color=INK, lw=0.8))
        bx.plot([9.97, 10.15], [y - .12, y + .2], color=INK, lw=0.8)
        for k in range(7):
            x = k * 1.15 + (k // 2) * 0.55
            a, u = total[6 * k + q], chosen[6 * k + q]
            bx.add_patch(plt.Circle((x, y), 0.4, fc="white", ec=SOFT, lw=0.8))
            deg = np.degrees([u, 0]) if u > 0 else np.degrees([0, u])
            bx.add_patch(Wedge((x, y), 0.4, 90 - deg[0], 90 - deg[1], fc=ORANGE, ec="none"))
            bx.plot([x, x + .37 * math.sin(a)], [y, y + .37 * math.cos(a)], color=INK, lw=1.3)
    for l in range(3):
        for q in range(5):
            x = (2 * l + 1) * 1.15 + l * 0.55 + (.62 if q % 2 == 0 else .8)
            bx.plot([x, x], [5 - q, 4 - q], color=BLUE, lw=1.1, marker="o", ms=2.6)
    for k in range(7):
        bx.text(k * 1.15 + (k // 2) * 0.55, 5.72, "$R_Y$" if k % 2 == 0 else "$R_Z$", ha="center")
    bx.set(xlim=(-1.2, 10.5), ylim=(-0.55, 6))
    save(fig, "shogi_circuit")


def oracle_figure():
    """The rules circuit: its blocks, and three gates taken from the gate list, for the board of the circuit figure."""
    o, p, sq = rules_oracle(), middle_game(), lambda t: 5 * (int(t[1]) - 1) + "abcde".index(t[0])
    size = {k: b - a for k, (a, b) in o.blocks.items()}
    assert sum(size.values()) == len(o.gates) and size["answer"] == 1
    fig = plt.figure(figsize=(6.8, 6.6))
    top, *low = fig.add_axes([0, .53, 1, .47]), fig.add_axes([0, 0, .36, .5]), fig.add_axes([.36, 0, .34, .5]), fig.add_axes([.72, 0, .28, .5])
    for a in (top, *low):
        a.axis("off")
    # a: registers against blocks
    wires = [("move", 11, "from, to, promote"), ("position", 110, "25 squares, king, hand"), ("piece, taken", 8, "moved and captured"), ("rays", 8, "one per direction"),
             ("count, hit", 5, "replies to a pawn drop"), ("pseudo", 1, "pseudo-legal"), ("mate", 1, "by a pawn drop"), ("legal", 1, "output")]
    ys = [len(wires) - i for i in range(len(wires))]
    top.set(xlim=(-3.1, 12.3), ylim=(-.4, 10.5))
    top.text(-3.05, 10.25, "a  complete circuit, 145 qubits", va="center", fontsize=9)
    for (name, n, note), y in zip(wires, ys):
        top.plot([0, 12.2], [y, y], color=SOFT, lw=.8, zorder=0)
        top.text(-.55, y + (.17 if note else 0), name, ha="right", va="center", fontsize=8.5)
        top.text(-.55, y - .22, note, ha="right", va="center", fontsize=6.3, color=SOFT)
        if n > 1:
            top.plot([.12, .28], [y - .14, y + .14], color=SOFT, lw=.8)
        top.text(-.05, y + .2, n, ha="center", va="center", fontsize=6.8, color=SOFT)
    M, P, T, A, C, S, D, L = range(8)
    steps = [("move possible", "pseudo-\nlegal\nmove", (M, P), (S,)), ("make the move", "perform\nthe\nmove", (M,), (P, T)), ("count answers", "count\nreplies to\npawn drop", (M, P), (A, C)),
             ("pawn mate", "detect\npawn-drop\nmate", (M, P, C), (D,)), ("uncount answers", "uncompute\ncount", (M, P), (A, C)), ("king attacked", "attacks\non own\nking", (P,), (A,)),
             ("answer", "set\noutput", (A, S, D), (L,)), ("undo", "uncompute\nancillas", (M,), (P, T, A, C, S, D))]
    for i, (key, text, reads, writes) in enumerate(steps):
        x = 1.15 + 1.42 * i
        hi, lo = ys[min(reads + writes)], ys[max(reads + writes)]
        top.plot([x, x], [hi, lo], color=BLUE, lw=1.1, zorder=1)
        if key == "answer":
            for w in reads:
                top.plot(x, ys[w], "o", ms=5.5, mfc=BLUE if w == S else "white", mec=BLUE)
            top.add_patch(matplotlib.patches.Ellipse((x, ys[L]), .3, .44, fc="white", ec=BLUE, lw=1.2, zorder=3))
            top.plot([x, x], [ys[L] - .22, ys[L] + .22], color=BLUE, lw=1.2, zorder=4), top.plot([x - .15, x + .15], [ys[L]] * 2, color=BLUE, lw=1.2, zorder=4)
        else:
            for w in reads:
                top.plot(x, ys[w], "o", ms=5, color=BLUE)
            groups = []                                         # neighbouring registers share one box
            for w in writes:
                groups[-1].append(w) if groups and groups[-1][-1] == w - 1 else groups.append([w])
            for g in groups:
                top.add_patch(Rectangle((x - .36, ys[g[-1]] - .36), .72, len(g) - 1 + .72, fc="#e4effc", ec=BLUE, lw=1, zorder=2))
        top.text(x, 9.05, text, ha="center", va="center", fontsize=7, linespacing=1.1)
        top.text(x, .05, f"{size[key]:,}", ha="center", va="center", fontsize=7.5)
    top.text(-.55, .05, "gates", ha="right", va="center", fontsize=7.5)

    # b-d: single gates, as they stand in the list
    label = {}
    for name, reg in o.registers.items():
        for i, q in enumerate(reg):
            label[q] = (name, i)
    def gate(block, wanted):
        a, b = o.blocks[block]
        got = [g for g in o.gates[a:b] if wanted(dict([(q, 1) for q in g[0]] + [(q, 0) for q in g[1]]))]
        return got
    def value(ctrl, reg):
        return sum(ctrl[q] << i for i, q in enumerate(reg)) if all(q in ctrl for q in reg) else None
    def draw(ax, title, g, groups, target, width=1.0):
        pos, neg, t = g
        ctrl, y, used = {**{q: 1 for q in pos}, **{q: 0 for q in neg}}, 0, []
        for text, qs in groups:
            top_y = y
            for q in qs:
                ax.plot([0, 1], [-y, -y], color=SOFT, lw=.7, zorder=0)
                ax.plot(.5, -y, "o", ms=4.6, mfc=BLUE if ctrl[q] else "white", mec=BLUE, zorder=3)
                used.append(q)
                y += 1
            ax.text(-.12, -(top_y + y - 1) / 2, text, ha="right", va="center", fontsize=7, linespacing=1.05)
            if len(qs) > 1:
                ax.plot([-.06, -.06], [-top_y + .25, -y + .75], color=SOFT, lw=.8)
            y += .55
        assert sorted(used) == sorted(ctrl), (title, len(used), len(ctrl))
        ax.plot([0, 1], [-y, -y], color=SOFT, lw=.7, zorder=0)
        ax.plot([.5, .5], [0, -y - .42], color=BLUE, lw=1.1, zorder=1)
        ax.add_patch(matplotlib.patches.Ellipse((.5, -y), .17, .84, fc="white", ec=BLUE, lw=1.2, zorder=2))
        ax.plot([.5, .5], [-y - .42, -y + .42], color=BLUE, lw=1.1, zorder=4), ax.plot([.415, .585], [-y, -y], color=BLUE, lw=1.1, zorder=4)
        ax.text(-.12, -y, target, ha="right", va="center", fontsize=7)
        ax.set(xlim=(-1.55, 1.1), ylim=(-26.5, 2.4))
        ax.text(-1.5, 1.7, title, va="center", fontsize=9)
    c2, a4, b3, a1, a5 = map(sq, ("c2", "a4", "b3", "a1", "a5"))
    assert p.board[c2] == B and Move(c2, a4, False) in p.legal_moves
    g, = gate("move possible", lambda c: value(c, o.frm) == c2 and value(c, o.to) == a4 and value(c, o.sq[c2]) == OWN[B])
    draw(low[0], "b  bishop move from c2 to a4", g, [("move starts on c2", o.frm), ("move ends on a4", o.to), ("no promotion", [o.promo]), ("our bishop on c2", o.sq[c2]), ("b3 is empty", o.sq[b3]), ("not our piece on a4", [o.sq[a4][3]])], "pseudo")
    g, = gate("king attacked", lambda c: value(c, o.sq[a1]) == OWN[K] and value(c, o.sq[a5]) == ENEMY[ROOK])
    draw(low[1], "c  check by the rook on a5", g, [("our king on a1", o.sq[a1]), ("a2 is empty", o.sq[5]), ("a3 is empty", o.sq[10]), ("a4 is empty", o.sq[15]), ("their rook on a5", o.sq[a5])], f"ray {label[g[2]][1] + 1}")
    g = o.gates[o.blocks["answer"][0]]
    draw(low[2], "d  output gate", g, [("pseudo", [o.pseudo]), ("no mate", [o.mate]), ("no check from\nany of the\n8 directions", o.rays)], "legal")
    save(fig, "shogi_oracle")
    tof = lambda n: max(0, 2 * n - 3)
    macro("orMoveGates", f"{size['move possible']:,}"), macro("orAttackGates", f"{size['king attacked']:,}")
    g, = gate("move possible", lambda c: value(c, o.frm) == c2 and value(c, o.to) == a4 and value(c, o.sq[c2]) == OWN[B])
    n = len(g[0]) + len(g[1])
    macro("orBishopControls", n), macro("orBishopToffoli", tof(n)), macro("orBishopCz", 6 * tof(n))


def shogi_board(ax, p, moves=()):
    """The board from the mover's side, with arrows for moves."""
    ax.set_aspect("equal"), ax.axis("off")

    def piece(x, y, c):
        up, k = (1, c) if c < 11 else (-1, c - 10)
        shape = np.array([[0, .43], [.3, .27], [.38, -.4], [-.38, -.4], [-.3, .27]]) * [1, up] + [x, y]
        ax.add_patch(Polygon(shape, fc="#f6f0df" if up == 1 else "#d9d9d9", ec=INK, lw=0.7))
        ax.text(x, y - .05 * up, LETTERS[k], ha="center", va="center", rotation=0 if up == 1 else 180, fontsize=9)

    where = {}
    for s, c in enumerate(p.board):
        r, f = divmod(s, 5)
        ax.add_patch(Rectangle((f, r), 1, 1, fc="white", ec=SOFT, lw=0.8))
        where[s] = (f + .5, r + .5)
        if c:
            piece(f + .5, r + .5, c)
    for side, y in ((0, -.65), (1, 5.65)):
        x = 1.6
        for i, n in enumerate(p.hands[side]):
            for _ in range(n):
                piece(x, y, i + 1 + 10 * side)
                where.setdefault(25 + i if side == 0 else ("far", i), (x, y))
                x += .85
        ax.text(0, y, "QPU" if side == 0 else "engine", va="center", color=SOFT, fontsize=7.5)
    for m, colour in moves:
        ax.annotate("", where[m.to], where[m.frm], arrowprops=dict(arrowstyle="-|>,head_length=.5,head_width=.25", color=colour, lw=2.4, shrinkA=5, shrinkB=1))
    ax.set(xlim=(-.1, 5.1), ylim=(-1.2, 6.2))


def evidence_figure(game=0, step=3):
    """One move of a real game, from the board to the QPU and back, and what is left when parts are pulled out."""
    from shogi_evidence import BITS, MATCH, decisions
    match, z, ev, net = json.loads(MATCH.read_text()), np.load(BITS), load("evidence"), primed()
    d = [d for d in decisions(match) if d["game"] == game][step]
    first = np.concatenate([[0], np.cumsum(z["rows"])])
    t, J, copies = d["turn"], int(z["rows"][d["turn"]]) // net.members, z["wires"].shape[1]
    counts = z["counts"][first[t]:first[t + 1]].reshape(net.members, J, 64)
    v = np.where(d["row"] < 0, d["fixed"], -np.einsum("mbk,mk->b", counts / 256, net.c.astype(float))[d["row"]] / net.members)
    exact = np.where(d["row"] < 0, d["fixed"], -net.values(d["boards"]))
    order = np.argsort(-v)
    best, b = order[0], d["row"][order[0]]
    assert d["moves"][best] == d["played"]
    hues = [BLUE, ORANGE, AQUA, "#8a5cd6"]
    fig = plt.figure(figsize=(6.8, 5.6))
    top = fig.add_gridspec(1, 3, left=0, right=1, top=.96, bottom=.47, width_ratios=[1, 1.5, 1.05], wspace=.12)
    low = fig.add_gridspec(1, 2, left=.075, right=1, top=.35, bottom=.02, width_ratios=[1.25, 1], wspace=.62)
    ax = fig.add_subplot(top[0])
    shogi_board(ax, d["now"], [(d["played"], ORANGE)])
    ax.set_title("a  the position", y=1.0)

    cx = fig.add_subplot(top[1])
    cx.axis("off"), cx.set_aspect("equal")
    at = {20 * r + f: (f, -2 * r) for r in range(8) for f in range(16)}
    for x, y in z["edges"].tolist():
        if y % 20 >= 16 and x // 20 == y // 20:
            at[y] = (at[x][0], at[x][1] - 1)
    wires = z["wires"][t]
    busy = {int(q) for w in wires for q in w}
    mine = {int(q): m for m in range(net.members) for q in wires[(m * J + b) % copies]}
    line = {tuple(sorted(map(int, w[i:i + 2]))) for w in wires for i in range(5)}
    for x, y in z["edges"].tolist():
        on = (x, y) in line
        colour = hues[mine[x]] if on and x in mine else "#b5b5b5" if on else RULE
        cx.plot(*zip(at[x], at[y]), color=colour, lw=2.6 if on and x in mine else 1.4 if on else .7, zorder=1)
    for q, (x, y) in at.items():
        cx.plot(x, y, "o", ms=5.4 if q in mine else 3.6, color=hues[mine[q]] if q in mine else "#b5b5b5" if q in busy else "white",
                mec="white" if q in mine else "#b5b5b5", mew=.6, zorder=2)
    cx.set_title("b  qubits used for this move", y=1.0)

    hx = top[2].subgridspec(4, 1, hspace=.55)
    for m in range(net.members):
        a, o = fig.add_subplot(hx[m]), np.argsort(net.c[m])
        a.bar(range(64), counts[m, b][o], width=.8, color=hues[m])
        a.set(xticks=[], yticks=[], xlim=(-1, 64))
        a.spines["left"].set_visible(False), a.grid(False)
        a.text(1, .97, f"average {counts[m, b] @ net.c[m] / 256:+.2f}".replace("-", "\N{MINUS SIGN}"), transform=a.transAxes, ha="right", va="top", fontsize=7, color=INK)
        if m == 0:
            a.set_title("c  measured bitstrings")
        if m == net.members - 1:
            a.set_xlabel("64 bitstrings, by learned score", fontsize=7.5)

    vx, n = fig.add_subplot(low[0]), 10
    vx.barh(range(n), v[order[:n]], height=.62, color=[ORANGE] + ["#a9c9ee"] * (n - 1))
    vx.plot(exact[order[:n]], range(n), "|", ms=9, mew=1.6, color=INK)
    vx.set_yticks(range(n), [d["now"].uci(d["moves"][i]) for i in order[:n]], color=INK, fontsize=7.5)
    vx.invert_yaxis(), vx.grid(axis="y", visible=False), vx.axvline(0, color=SOFT, lw=.8)
    vx.set_title(f"d  value of the best {n} of {len(v)} moves"), vx.set_xlabel("bars: measured; ticks: exact")
    gx, rows = fig.add_subplot(low[1]), [("coherent circuit", "trained circuit"), ("no CZ gates", "CZ gates removed"), ("dephased", "measured after every layer"), ("random bits", "coin flips for bits")]
    for i, (label, key) in enumerate(rows):
        g = ev["games"][key]
        gx.barh(i, g["score"], height=.62, color=BLUE if i == 0 else "#a9c9ee", xerr=g["ci"], error_kw=dict(ecolor=INK, elinewidth=1))
        gx.text(g["score"] + g["ci"] + .03, i, f"{100 * g['score']:.0f} %", va="center", fontsize=7.5)
    gx.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK), gx.invert_yaxis(), gx.grid(axis="y", visible=False)
    gx.set(xlim=(0, 1.1), xticks=[0, .5, 1]), gx.set_title("e  ablation of trained model"), gx.set_xlabel("score against two-ply search")
    save(fig, "shogi_evidence")
    macro("evDecisions", ev["decisions"]), macro("evRules", ev["by_rules"]), macro("evCircuit", ev["by_circuit"]), macro("evBits", f"{ev['bitstrings'] / 1e6:.2f}")
    macro("evCircuits", f"{ev['circuits']:,}"), macro("evMove", d["now"].uci(d["played"])), macro("evMoves", len(v))
    for name, key in (("Qpu", "qpu"), ("Swapped", "swapped"), ("Coin", "coin"), ("NoCz", "no_cz"), ("Walk", "walk")):
        macro("evSame" + name, pct(ev["same"][key]))
    for name, key in (("Full", "trained circuit"), ("NoCz", "CZ gates removed"), ("Walk", "measured after every layer"), ("Coin", "coin flips for bits")):
        macro("evGames" + name, pct(ev["games"][key]["score"]))
    assert ev["replayed"] == ev["decisions"]


def stream_figure():
    d = load("stream")
    s = d["sampled"]
    x = [r["draws"] for r in s]
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for key, colour, label in (("frozen", ORANGE, "draws shared by all shots"), ("fresh", BLUE, "new draws for every shot")):
        ax.loglog(x, [r[key] for r in s], marker="o", color=colour, label=label)
        slope = np.polyfit(np.log(x[-3:]), np.log([r[key] for r in s][-3:]), 1)[0]
        ax.annotate(f"slope {slope:.2f}", (x[-1], s[-1][key]), xytext=(7, -3), textcoords="offset points", color=INK, fontsize=8, annotation_clip=False)
        macro(f"slope{key.capitalize()}", f"{slope:.2f}")
    ax.loglog(x, [r["bound"] for r in s], color=SOFT, ls="--", lw=1.2, label="bound of the theorem")
    ax.set_xticks(x, x)
    ax.minorticks_off()
    ax.set(xlabel="random draws $T$ per angle", ylabel="error of the value")
    ax.legend(loc="upper right"), ax.set_ylim(top=2e4)
    save(fig, "shogi_stream")
    e = d["experience"]
    macro("streamLoose", f"{s[-1]['bound'] / s[-1]['fresh']:.0f}")
    macro("expSteps", f"{e['steps']:,}")
    macro("expErr", f"{{{math.ceil(math.log10(e['error']))}}}")
    macro("expTypical", f"{e['typical_rotation']:.4f}")
    assert all(r["holds"] for r in s) and d["order_error"] < 1e-12


def learning_figure():
    lad, mat, log = load("ladder"), load("mates"), load("priming")
    n = len(lad["positions"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(wspace=0.62))
    elo = [lad["elo"][f"round {i}"] for i in range(n)]
    ax.plot(range(n), elo, marker="o", color=BLUE)
    ax.annotate(f"{elo[0]:.0f}", (0, elo[0]), xytext=(8, -4), textcoords="offset points", va="center")
    ax.annotate(f"{elo[-1]:.0f}", (n - 1, elo[-1]), xytext=(0, 7), textcoords="offset points", ha="center")
    for name, label in (("random", "random mover"), ("greedy", "greedy"), ("search 2", "search, 2 plies"), ("search 3", "search, 3 plies")):
        ax.axhline(lad["elo"][name], color=SOFT, lw=1, ls="--")
        ax.text(n - 0.72, lad["elo"][name], label, va="center", color=SOFT, fontsize=7.5)
    ax.set_xticks(range(n), [short(x) for x in lad["positions"]])
    ax.set(title="Rating (Elo)", xlabel="self-play positions", ylim=(min(elo + [0]) - 60, max(max(elo), lad["elo"]["search 3"]) + 130))
    players = [f"round {i}" for i in range(n)]
    at = [mat["players"][p] for p in players]
    y, w = [r["found"] for r in at], [r["won"] for r in at]
    fore = load("foresight")["snapshots"]
    for key, colour, label in (("all", BLUE, "among all moves"), ("checks", ORANGE, "among checking moves")):
        bx.errorbar(range(n), [r[key]["score"] for r in fore], [r[key]["ci"] for r in fore], marker="o", color=colour, elinewidth=1, label=label)
    bx.axhline(.5, color=SOFT, lw=1, ls="--")
    bx.text(n - 1, .485, "chance", ha="right", va="top", color=SOFT, fontsize=7.5)
    bx.legend(loc="lower right", bbox_to_anchor=(1.02, .04), fontsize=7.5)
    bx.set_xticks(range(n), [short(x) for x in lad["positions"]])
    bx.set(title="Probability that mate ranks higher", xlabel="self-play positions", ylim=(0, 1.04))
    bx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    save(fig, "shogi_learning")
    first, last = log[0], log[-1]
    macro("nPositions", f"{last['positions'] / 1e6:.1f} million")
    macro("eloGain", round(elo[-1]) - round(elo[0]))
    macro("sTwoStart", pct(first["search 2"])), macro("sTwoEnd", pct(last["search 2"]))
    macro("sGreedyStart", pct(first["greedy"])), macro("sGreedyEnd", pct(last["greedy"]))
    macro("sRandomStart", pct(first["random"]))
    macro("mateStart", pct(y[0])), macro("mateEnd", pct(y[-1])), macro("matePeak", pct(max(y))), macro("wonStart", pct(w[0])), macro("wonEnd", pct(w[-1])),
    macro("mateValueStart", f"{at[0]['value_mate']:.2f}"), macro("mateValueEnd", f"{at[-1]['value_mate']:.2f}"), macro("mateN", mat["positions"])
    three, two = mat["players"]["search 3"]["found"], mat["players"]["search 2"]["found"]
    macro("mateSearch", f"For comparison, the material searches two and three plies deep choose a mating move in {pct(two)} and {pct(three)} of the positions.")
    macro("resultsSentence", f"In 1000 games per opponent the final snapshot scores {pct(last['random'], 1)} against the random mover, {pct(last['greedy'], 1)} against the greedy opponent, {pct(last['search 2'], 1)} against the two-ply search and {pct(last['search 3'], 1)} against the three-ply search. The corresponding initial scores are {pct(first['random'], 1)}, {pct(first['greedy'], 1)}, {pct(first['search 2'], 1)} and {pct(first['search 3'], 1)}.")


def arms_figure():
    rows = [json.loads(line) for line in (R / "shogi_arms.jsonl").read_text().splitlines()]
    arms = {}
    for r in rows:
        arms.setdefault(r["arm"], []).append(r["log"])
    final = lambda a, k="search 2": np.array([log[-1][k] for log in arms[a]])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw=dict(wspace=0.75))
    shown = [("circuit", BLUE, "circuit"), ("coin device", ORANGE, "random bits"), ("coin labels", AQUA, "random labels")]
    for name, colour, label in shown:
        x = [m["positions"] for m in arms[name][0]]
        y = np.array([[m["search 2"] for m in log] for log in arms[name]])
        ax.fill_between(range(len(x)), y.min(0), y.max(0), color=colour, alpha=0.18, lw=0)
        ax.plot(range(len(x)), y.mean(0), marker="o", color=colour, label=label)
    ax.set_xticks(range(len(x)), [short(v) for v in x])
    ax.set(title="Score against the two-ply search", xlabel="self-play positions", ylim=(0, 1))
    ax.legend(loc="upper left")
    names = ["ensemble 4", "ensemble 2", "circuit", "no CZ", "dephased", "tanh layer", "linear", "8 qubits", "4 qubits", "2 qubits", "1 layer", "coin device", "coin labels"]
    labels = {"circuit": "6 qubits, 3 layers", "dephased": "dephased", "ensemble 2": "2 circuits", "ensemble 4": "4 circuits", "coin device": "random bits", "coin labels": "random labels"}
    if DRAFT:
        names = [n for n in names if n in arms]
        macro("draftArms", ", ".join(f"{len(v)} for {k}" for k, v in arms.items()))
    for i, a in enumerate(names[::-1]):
        v = final(a)
        bx.barh(i, v.mean(), height=0.62, color=BLUE if a == "circuit" else "#a9c9ee")
        bx.plot(v, [i] * len(v), "o", ms=3.4, color=INK)
    bx.set_yticks(range(len(names)), [labels.get(a, a) for a in names[::-1]], color=INK)
    bx.grid(axis="y", visible=False)
    bx.set(title="Final score, all variants", xlim=(0, 1), xlabel="against the two-ply search")
    save(fig, "shogi_arms")
    say = lambda a, k="search 2": f"{pct(final(a, k).mean())}"
    macro("armSeeds", "three" if DRAFT else {3: "three", 2: "two"}[min(map(len, arms.values()))])
    macro("armCoinLabels", say("coin labels", "greedy")), macro("armCoinLabelsTwo", say("coin labels")), macro("armCoinDeviceTwo", say("coin device"))
    macro("armUntrainedGreedy", pct(np.mean([log[0]["greedy"] for log in arms["circuit"]]))), macro("armUntrainedTwo", pct(np.mean([log[0]["search 2"] for log in arms["circuit"]])))
    summary = {a: dict(mean=float(final(a).mean()), runs=final(a).round(3).tolist(), greedy=float(final(a, "greedy").mean())) for a in arms}
    for a, v in summary.items():
        print(f"{a:12s} {v['mean']:.3f} {v['runs']} greedy {v['greedy']:.3f}")
    for name in arms:
        macro("arm" + "".join(w.capitalize() for w in name.replace("2", "two").replace("4", "four").replace("8", "eight").replace("1", "one").split()) + "Mean", say(name))


def coherence_figure():
    """The two comparisons with separate tuning: four models of the six units, and two wirings with and without CZ gates."""
    from shogi_coherence import permutation
    read = lambda f: [d for d in map(json.loads, (R / f"shogi_{f}.jsonl").read_text().splitlines()) if d["stage"] == "confirm"]
    grid, wires = read("coherence"), read("wiring")
    left = [("circuit", "coherent circuit", "Circuit"), ("layer", "dephased after\nevery layer", "Layer"), ("piece", "dephased after\nevery piece", "Piece"), ("bits", "six classical bits", "Bits")]
    x = {k: [d["score"] for d in grid if d["model"] == k] for k, _, _ in left}
    y = {(w, g): [d["score"] for d in wires if (d["wiring"], d["gates"]) == (w, g)] for w in ("all", "one") for g in ("cz", "none")}
    assert all(len(v) == 8 for v in [*x.values(), *y.values()])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=.62))
    def strip(ax, rows):
        for i, (label, v, colour) in enumerate(rows[::-1]):
            ax.plot(sorted(v), i + np.linspace(-.13, .13, 8), ".", color=colour, ms=6, alpha=.65)
            ax.plot([np.mean(v)] * 2, [i - .27, i + .27], color=colour, lw=2.2)
            ax.annotate(pct(np.mean(v), 1).replace("\\", ""), (.62, i), va="center", color=INK, fontsize=8)
        ax.set_yticks(range(len(rows)), [q[0] for q in rows[::-1]], color=INK)
        ax.grid(axis="y", visible=False)
        ax.set(xlim=(.2, .7), xlabel="score against two-ply search")
        ax.set_xticks([.2, .3, .4, .5, .6])
    strip(a, [(label, x[k], BLUE if k == "circuit" else ORANGE) for k, label, _ in left])
    strip(b, [(f"{w}, {n}", y[k, g], c) for k, w in (("all", "all qubits"), ("one", "one qubit")) for g, n, c in (("cz", "CZ", BLUE), ("none", "no CZ", ORANGE))])
    a.set_title("Coherence"), b.set_title("Wiring and CZ gates")
    save(fig, "shogi_coherence")
    tune = {}
    for d in map(json.loads, (R / "shogi_coherence.jsonl").read_text().splitlines()):
        if (d["stage"], d["model"]) == ("tune", "circuit"):
            tune.setdefault((d["layers"], d["lr"], d["spread"]), []).append(d["score"])
    for n, name in ((1, "One"), (3, "Three")):
        macro("tune" + name, pct(max(np.mean(v) for k, v in tune.items() if k[0] == n)))
    half = lambda u, v: 2.145 * np.sqrt((np.var(u, ddof=1) + np.var(v, ddof=1)) / 8)     # 95 %, t distribution with 14 degrees of freedom
    for k, _, name in left:
        macro("coh" + name, pct(np.mean(x[k]))), macro("coh" + name + "One", pct(np.mean(x[k]), 1))
        if k != "circuit":
            p, d, h = permutation(x["circuit"], x[k]), np.mean(x["circuit"]) - np.mean(x[k]), half(x["circuit"], x[k])
            macro("coh" + name + "P", f"{p:.3f}" if p < .1 else f"{p:.2f}"), macro("coh" + name + "Low", f"${100 * (d - h):.0f}$"), macro("coh" + name + "High", f"${100 * (d + h):+.0f}$")
    for k, name in (("all", "All"), ("one", "One")):
        p = permutation(y[k, "cz"], y[k, "none"])
        assert p > .05
        macro("wire" + name + "Cz", pct(np.mean(y[k, "cz"]), 1)), macro("wire" + name + "None", pct(np.mean(y[k, "none"]), 1)), macro("wire" + name + "P", f"{p:.2f}")
    assert permutation(x["circuit"], x["layer"]) > .05 and permutation(x["circuit"], x["bits"]) > .05 and 1 / 60 < permutation(x["circuit"], x["piece"]) < .05


def noise_figure():
    noise, shots = load("noise"), load("shots")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(wspace=0.25), sharey=True)
    for a, data, x in ((ax, noise, [f"×{r['noise']}" if r["noise"] != "coin" else "\nrandom\nbits" for r in noise]), (bx, shots, [r["shots"] or "∞" for r in shots])):
        for key, colour, label in (("greedy", AQUA, "against greedy"), ("search 2", BLUE, "against two-ply search"), ("itself", ORANGE, "against itself, exact")):
            if key in data[0]:
                a.errorbar(range(len(data)), [r[key]["score"] for r in data], [r[key]["ci"] for r in data], marker="o", color=colour, label=label, elinewidth=1)
        a.set_xticks(range(len(data)), x)
        a.set_ylim(0, 1.04)
    ax.set(xlabel="error rates relative to Heron r3", ylabel="score", title="Noise")
    bx.set(xlabel="shots per circuit, at Heron noise", title="Shots")
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "shogi_noise")
    at = {r["noise"]: r for r in noise}
    macro("noiseExactBig", pct(at[0]["search 2"]["score"]))
    macro("noiseZero", pct(at[0]["search 2"]["score"])), macro("noiseOne", pct(at[1]["search 2"]["score"]))
    macro("noiseOneShare", pct(at[1]["search 2"]["score"] / at[0]["search 2"]["score"]))
    q = []
    p1, p2, g, lam, ro = heron_noise(1)
    idle = 1 - np.sqrt(1 - g) + g / 2 + lam / 2              # half the diamond distance of damping and dephasing from doing nothing, at most
    macro("faultProb", f"{24 * .75 * p1 + 15 * 15 / 16 * p2 + 18 * idle + 6 * ro:.3f}")
    fault, t = float(MACROS["faultProb"]), np.sqrt(2 * np.log(2 * 35 / .05) / (256 * 4))
    macro("boundFirst", f"{2 * (2 * fault + t):.2f}")
    net = primed()
    boards = [Position().push(m).push(k) for m in Position().legal_moves for k in Position().push(m).legal_moves[:6]]
    exact = net.values(boards)
    for k, name in ((1, "One"), (10, "Ten")):
        noisy, out = [], np.empty(64)
        for a in net.angles(boards).transpose(1, 0, 2):
            v = 0
            for e in range(net.members):
                sp.noisy_probabilities(a[e].astype(float), 6, 3, 0, heron_noise(k), out)
                v += out @ net.c[e] / net.members
            noisy.append(v)
        macro(f"slope{name}", f"{np.polyfit(exact, noisy, 1)[0]:.2f}")
        if k == 1:
            macro("boundSecond", f"{2 * t / np.polyfit(exact, noisy, 1)[0]:.2f}")
        macro(f"corr{name}", f"{np.corrcoef(exact, noisy)[0, 1]:.3f}")
    for r in noise:
        print("noise", r["noise"], {k: round(v["score"], 3) for k, v in r.items() if k != "noise"})
    for r in shots:
        print("shots", r["shots"], round(r["itself"]["score"], 3), round(r["search 2"]["score"], 3))


def device_figure():
    main, coin = load("device_main"), load("device_coin")
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ends = []
    for d, style in ((main, "-"), (coin, "--")):
        x = [r["seconds"] / 60 for r in d["log"]]
        for key, colour, label in (("greedy", AQUA, "against greedy"), ("search 2", BLUE, "against two-ply search")):
            ax.plot(x, [r[key]["score"] for r in d["log"]], style, color=colour, marker="o" if style == "-" else None, ms=3.5,
                    label=label + ("" if style == "-" else ", random bits"))
    ax.set(xlabel="processor time (minutes)", ylabel="score", ylim=(0, 1.04), xlim=(0, None))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    save(fig, "shogi_device")
    a, b, c = main["log"][0], main["log"][-1], coin["log"][-1]
    macro("devStart", pct(a["greedy"]["score"])), macro("devEnd", pct(b["greedy"]["score"]))
    macro("devCoinEnd", pct(c["greedy"]["score"])), macro("devStartTwo", pct(a["search 2"]["score"])), macro("devEndTwo", pct(b["search 2"]["score"]))
    macro("devFrom", f"{main['start']:,}".replace(",", "{,}")), macro("devUpdates", b["update"]), macro("devPerUpdate", f"{b['seconds'] / b['update']:.0f}")
    macro("devControlSentence", f"With random bits in place of the measurements the final scores are {pct(c['greedy']['score'])} and {pct(c['search 2']['score'])}.")


def relearn_figure():
    """What the circuit had learned after every ten jobs on the QPU, next to simulated runs and to runs on random bits."""
    get = lambda pat: [load(f.stem[6:]) for f in sorted(R.glob(f"shogi_curve_{pat}*.json"))]
    real, sims, coins = get("ibm_kingston")[0], get("sim1ibm_kingston"), get("coin")
    assert len(sims) == len(coins) == 3
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(wspace=0.12), sharey=True)
    for ax, foe, title in zip(axes, ("random", "greedy"), ("Against the random mover", "Against the greedy opponent")):
        for runs, style in ((coins, dict(color=SOFT, ls="--", lw=1.1, label="random bits")), (sims, dict(color=ORANGE, lw=1.1, label="simulated QPU"))):
            for k, run in enumerate(runs):
                ax.plot([x["update"] for x in run["log"]], [x[foe]["score"] for x in run["log"]], **{**style, "label": style["label"] if k == 0 else None})
        ax.plot([x["update"] for x in real["log"]], [x[foe]["score"] for x in real["log"]], "o-", color=BLUE, ms=4, label="ibm_kingston")
        ax.set(xlabel="jobs", title=title, ylim=(0, 1.04), xticks=range(0, 121, 20))
    axes[0].set_ylabel("score")
    axes[1].legend(*[x[::-1] for x in axes[1].get_legend_handles_labels()], loc="upper left", fontsize=7.5)
    save(fig, "shogi_relearn")
    end = lambda run: run["log"][-1]["greedy"]["score"]
    at = lambda run, foe: [x[foe]["score"] for x in run["log"]]
    g, k = at(real, "greedy"), int(np.argmax(at(real, "greedy")))
    assert all(min(at(r, "greedy")[1:4]) < at(r, "greedy")[0] - .05 for r in [real] + sims)
    highs = sorted(max(at(r, "random")) for r in coins)
    assert highs[1] < .8 < highs[2] and max(max(at(r, "greedy")) for r in coins) < min(max(at(r, "greedy")) for r in [real] + sims) - .1
    macro("relearnSentence", f"The learning curves are not monotonic. In the hardware run and in all three simulated runs the score first decreases; on hardware it falls to {pct(min(g))} against the greedy opponent and reaches a maximum of {pct(g[k])} after {10 * k} jobs. One run with random bits temporarily reaches {pct(highs[2])} against the random mover, so that opponent alone does not provide a sensitive test. Against the greedy opponent no run with random bits exceeds {pct(max(max(at(r, 'greedy')) for r in coins))}.")
    assert end(real) > max(map(end, coins)) + .2 and min(map(end, sims)) > max(map(end, coins)) + .1


def replay():
    d = load("replay")
    real, others = d["real"]["greedy"], [x["greedy"] for x in d["shuffled"]]
    assert len(others) == 20 and real > max(others)
    macro("replayRuns", len(others)), macro("replayReal", pct(real)), macro("replayBest", pct(max(others))), macro("replayMean", pct(np.mean(others)))


def quantum_figure():
    """Two things a machine without quantum mechanics could not have done: slopes by RZ angles, and entanglement."""
    q, z, w = load("quantum_bits"), np.load(R / "shogi_quantum_rz.npz"), load("witness_ibm_kingston")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw=dict(wspace=0.3))
    x, y, lim = z["exact"].ravel(), z["measured"].ravel(), .27
    ax.plot([-lim, lim], [-lim, lim], color=SOFT, lw=1, ls="--")
    ax.axhline(0, color=ORANGE, lw=1.6)
    ax.plot(x, y, "o", ms=1.6, color=BLUE, alpha=.25, mew=0, rasterized=True)
    ax.text(.03, .97, "dashed: coherent circuit", transform=ax.transAxes, va="top", color=SOFT, fontsize=7.5)
    ax.text(-lim * .97, .012, "dephased model: 0", ha="left", va="bottom", color=INK, fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1, alpha=.85))
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="theoretical derivative", ylabel="measured derivative", title="Derivatives with respect to $R_Z$ angles")
    order = np.argsort(w["theory"])
    k = np.arange(len(order))
    bx.axhline(0, color=INK, lw=1)
    bx.plot(k, np.array(w["theory"])[order], color=SOFT, lw=1.2, ls="--", label="theory")
    for key, colour, label in (("intact", BLUE, "ibm_kingston"), ("without CZ", ORANGE, "ibm_kingston, no CZ")):
        bx.errorbar(k, np.array(w[key]["mean"])[order], np.array(w[key]["error"])[order], fmt="o", ms=2.6, color=colour, elinewidth=.8, label=label)
    bx.set(xlabel="circuits, sorted by theoretical value", ylabel="witness expectation value", title="Entanglement witness", ylim=(-.5, 1.05), xticks=[])
    bx.legend(loc="upper left", fontsize=7, ncol=1)
    save(fig, "shogi_quantum")
    g, t, sl = q["games"], q["training"]["all"], q["training"]["slopes"]
    n = load(f"hw_learn_ibm_kingston_{LEARN}")["circuits"]
    assert len(w["theory"]) - w["intact"]["below_zero"] == 1
    assert t["dephased"]["loses"] == t["no CZ"]["loses"] == 1 and w["without CZ"]["beyond"] == 0
    macro("qAll", f"{n:,}".replace(",", "{,}")), macro("qGameDephased", f"{100 * g['dephased']['loses']:.1f}\\%"), macro("qGameNoCz", f"{100 * g['no CZ']['loses']:.1f}\\%")
    for tag, d in (("Game", g), ("Train", t)):
        for name, key in (("Full", "circuit"), ("NoCz", "no CZ"), ("Dephased", "dephased")):
            macro(f"qBits{tag}{name}", f"{d[key]['bits_per_shot']:.2f}")
    macro("qRzRms", f"{sl['RZ']['rms']:.3f}"), macro("qRzNoise", f"{sl['RZ']['shot_noise']:.3f}"), macro("qRzCorr", f"{sl['RZ']['correlation']:.2f}"), macro("qRzNumber", f"{sl['RZ']['number']:,}".replace(",", "{,}"))
    macro("qNextRms", f"{sl['other qubits']['1']['rms']:.2f}"), macro("qNextNoise", f"{sl['other qubits']['1']['shot_noise']:.2f}"), macro("qNextCorr", f"{sl['other qubits']['1']['correlation']:.2f}")
    macro("witN", len(w["theory"])), macro("witPass", w["intact"]["beyond"]), macro("witMean", f"{np.mean(w['intact']['mean']):.2f}"), macro("witTheory", f"{np.mean(w['theory']):.2f}")
    macro("witError", f"{np.mean(w['intact']['error']):.3f}"), macro("witControl", f"{np.mean(w['without CZ']['mean']):.2f}"), macro("witSeconds", round(w["seconds"])), macro("witWrong", len(w["theory"]) - w["intact"]["below_zero"])
    f = load("foresight")["snapshots"]
    best = max(f, key=lambda x: x["checks"]["score"])
    assert abs(f[0]["all"]["score"] - .5) < f[0]["all"]["ci"] and f[-1]["checks"]["score"] - f[-1]["checks"]["ci"] > .7
    for tag, x in (("Start", f[0]), ("Peak", best), ("End", f[-1])):
        macro("fore" + tag, pct(x["all"]["score"])), macro("foreCheck" + tag, pct(x["checks"]["score"]))
    macro("mateSearchWon", pct(load("mates")["players"]["search 2"]["won"]))


def memory_figure():
    """Qubits or bits as the memory of a board: error of the predicted move values, and games between the two."""
    from shogi_coherence import permutation
    data = [json.loads(x) for x in (R / "shogi_memory.jsonl").read_text().splitlines()]
    got = lambda stage, **k: [d for d in data if d["stage"] == stage and all(d[x] == y for x, y in k.items())]
    models, sizes = ("qubits", "bits", "bits+", "coins"), (1, 2, 3, 4, 6)
    names, colours = {"qubits": "qubits", "bits": "bits", "bits+": "bits, deeper", "coins": "product"}, dict(zip(models, (BLUE, ORANGE, AQUA, SOFT)))
    rms = {(m, n): [d["rms"] for d in got("confirm", model=m, n=n)] for m in models for n in sizes}
    assert all(len(x) == 8 for x in rms.values())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=(1.25, 1), wspace=.28))
    shift = {"qubits": 0, "bits": .07, "bits+": -.07, "coins": 0}
    for m in reversed(models):
        a.plot([n + shift[m] for n in sizes], [np.mean(rms[m, n]) for n in sizes], color=colours[m], marker="osD^"[models.index(m)], label=names[m], lw=1.6, ms=4.5)
        for n in sizes:
            a.plot([n + shift[m]] * 8, rms[m, n], ".", color=colours[m], ms=3, alpha=.45)
    a.set(xticks=sizes, xlabel="memory units $n$", ylabel="r.m.s. error of move value", title="Regression error")
    a.legend(handles=a.get_legend_handles_labels()[0][::-1], fontsize=7.5)
    duel = {n: [d["duel"] for d in got("games", n=n)] for n in sizes}
    assert all(len(x) == 8 for x in duel.values())
    for n in sizes:
        b.plot(n + np.linspace(-.13, .13, 8), sorted(duel[n]), ".", color=BLUE, ms=5, alpha=.6)
        b.plot([n - .25, n + .25], [np.mean(duel[n])] * 2, color=BLUE, lw=2)
        b.annotate(f"{100 * np.mean(duel[n]):.1f}%", (n, max(duel[n])), (0, 5), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    b.axhline(.5, color=INK, lw=.8, ls=(0, (4, 3)))
    b.margins(y=.16)
    b.set(xticks=sizes, xlabel="memory units $n$", ylabel="score of the qubits", title="Games against best classical memory")
    save(fig, "shogi_memory")
    rows = []
    word = {1: "One", 2: "Two", 3: "Three", 4: "Four", 6: "Six"}
    for n in sizes:
        q, best = rms["qubits", n], min(models[1:], key=lambda m: np.mean(rms[m, n]))
        assert best == "bits+"
        p, x = permutation(q, rms[best, n]), np.array(duel[n]) - .5
        flips = np.abs((np.array(np.meshgrid(*[(1, -1)] * 8)).reshape(8, -1).T * x).mean(1))
        pg = float(np.mean(flips >= abs(x.mean()) - 1e-12))
        same, low = (lambda m: pct(np.mean([d["same"] for d in got("confirm", model=m, n=n)]))), [np.mean([d[k] for d in got("games", n=n)]) for k in ("qubits_greedy", "rival_greedy")]
        rows.append(f"{n} & {np.mean(q):.4f} & {np.mean(rms['bits', n]):.4f} & {np.mean(rms['bits+', n]):.4f} & {np.mean(rms['coins', n]):.4f} & {p:.4f} & {pct(np.mean(duel[n]), 1)} & {pg:.3f} & {pct(low[0])} & {pct(low[1])}" + r"\\")
        print(n, p, np.mean(duel[n]), pg)
        macro(f"mem{word[n]}Duel", pct(np.mean(duel[n]), 1))
    assert all(np.mean(rms["bits+", n + 1]) < np.mean(rms["qubits", n]) for n in (1, 2, 3)) and all(min(duel[n]) > .5 for n in (1, 2, 3, 4))
    (ROOT / "paper/shogi_memory.tex").write_text("\n".join(rows) + "\n")


def hardware_figure():
    """The real QPU next to a simulation with the error rates of that QPU on that day."""
    chips = [c for c in ("ibm_kingston", "ibm_fez") if (R / f"shogi_hw_values_{c}.json").exists()]
    real, sim = ({c: load(f"hw_values_{pre}{c}")["runs"] for c in chips} for pre in ("", "sim1"))
    main = chips[0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw=dict(wspace=0.3))
    ex, me = np.array(real[main][0]["exact"]), np.array(real[main][0]["measured"])
    lim = 1.05 * max(abs(ex).max(), abs(me).max())
    ax.plot([-lim, lim], [-lim, lim], color=SOFT, lw=1, ls="--")
    ax.plot(ex, me, "o", ms=3, color=BLUE, alpha=0.55, mew=0)
    ax.text(0.03, 0.97, "dashed: identity", transform=ax.transAxes, va="top", color=SOFT, fontsize=7.5)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="exact value of the circuit", ylabel="measured value", title=f"One job on {main}")
    for c, colour in zip(chips, (BLUE, ORANGE)):
        x = [r["fold"] for r in real[c]]
        bx.plot(x, [r["slope"] for r in real[c]], "o-", color=colour, label=f"{c}")
        bx.plot(x, [r["slope"] for r in sim[c]], "s--", color=colour, mfc="white", lw=1.2, label=f"{c}, simulated")
    bx.set_xticks(x)
    bx.set(xlabel="CZ gates per CZ of the circuit", ylabel="slope of measured vs. exact", ylim=(0, 1.08), title="Signal attenuation")
    bx.legend(loc="lower left", fontsize=7.5)
    save(fig, "shogi_hardware")
    names = {f"hw{'Real' if d is real else 'Sim'}": d for d in (real, sim)}
    for tag, d in names.items():
        one = d[main][0]
        macro(tag + "Slope", f"{one['slope']:.2f}"), macro(tag + "Corr", f"{one['correlation']:.3f}")
        macro(tag + "Rms", f"{one['rms']:.3f}"), macro(tag + "ShotNoise", f"{one['shot_noise']:.3f}"), macro(tag + "BoardCorr", f"{one['board_correlation']:.3f}")
        macro(tag + "SlopeFive", f"{d[main][-1]['slope']:.2f}"), macro(tag + "CorrFive", f"{d[main][-1]['correlation']:.2f}")
    macro("hwCircuits", len(ex)), macro("hwShots", real[main][0]["shots"])
    word = "zero one two three four five six seven eight nine ten".split()
    g, h, c = load("hw_games_ibm_kingston"), load("hw_games_sim1ibm_kingston"), load("hw_games_coin")
    macro("hwGames", g["games"]), macro("hwDecisions", g["decisions"]), macro("hwBoards", f"{g['boards']:,}".replace(",", "{,}")), macro("hwGameMinutes", f"{g['seconds'] / 60:.1f}")
    for tag, d in (("hwReal", g), ("hwSim", h), ("hwCoin", c)):
        macro(tag + "Score", pct(d["score"])), macro(tag + "ScoreCi", f"{100 * d['ci']:.0f}"), macro(tag + "Same", pct(d["same_move"])), macro(tag + "Regret", f"{d['regret']:.3f}")
    learnt = (R / f"shogi_hw_learn_ibm_kingston_{LEARN}.json").exists()
    assert learnt or DRAFT, "the training on the QPU is missing"
    runs = {tag: [load(f.stem[6:]) for f in sorted(R.glob(f"shogi_hw_learn_{pat}*{LEARN}.json"))] for tag, pat in (("Sim", "sim1ibm_kingston"), ("Coin", "coin"))}
    l, now = load(f"hw_learn_ibm_kingston_{LEARN}") if learnt else runs["Sim"][0], (lambda x: x if learnt else PENDING)
    macro("hwUpdates", l["updates"]), macro("hwLearnMinutes", now(f"{l['seconds'] / 60:.0f}")), macro("hwLearnPositions", f"{l['positions']:,}".replace(",", "{,}"))
    macro("hwSimSeeds", word[len(runs["Sim"])]), macro("hwCoinSeeds", word[len(runs["Coin"])]), macro("hwLearnShots", l["shots"])
    for key, k in (("Random", "random"), ("Greedy", "greedy")):
        macro(f"hwBefore{key}", pct(l["before"][k]["score"])), macro(f"hwAfter{key}", now(pct(l["after"][k]["score"])))
        for tag, group in runs.items():
            v = [x["after"][k]["score"] for x in group]
            macro(f"hw{tag}{key}", f"{100 * min(v):.0f} to {pct(max(v))}")
            print("QPU training", tag, k, sorted(round(x, 3) for x in v), "before", l["before"][k]["score"], "QPU", now(l["after"][k]["score"]))
    macro("hwDuel", now(pct(l["duel"]["score"])))
    for tag, group in runs.items():
        v = [x["duel"]["score"] for x in group]
        macro(f"hw{tag}Duel", f"{100 * min(v):.0f} to {pct(max(v))}")
    for tag, size in (("Many", "32x32x64x360"), ("Few", "32x32x1024x120")):
        v = [json.loads(f.read_text())["after"]["greedy"]["score"] for f in R.glob(f"shogi_hw_learn_sim1ibm_kingston*{size}.json")]
        macro(f"design{tag}", f"{100 * min(v):.0f} to {pct(max(v))}")
    spent = [np.mean([json.loads(f.read_text())["seconds"] for f in R.glob(f"shogi_hw_learn_sim1ibm_kingston*{size}.json")]) for size in ("32x32x1024x120", "32x32x64x360")]
    macro("designTime", f"{spent[0] / spent[1]:.1f}")
    e, f = load("hw_games_ibm_kingston_engine0"), load("hw_games_sim1ibm_kingston_engine0")
    macro("chipEngineGames", word[e["games"]]), macro("chipEngineWins", word[sum(p == 1 for p in e["points"])]), macro("chipEngineSeconds", f"{e['seconds']:.0f}")
    macro("chipEnginePerMove", f"{e['seconds'] / e['decisions']:.1f}")
    macro("simEngineScore", pct(f["score"])), macro("simEngineCi", f"{100 * f['ci']:.0f}")
    game = min((g for i, (g, p) in enumerate(zip(e["moves"], e["points"])) if p == 1 and i % 2 == 0), key=len).split()
    macro("chipGame", " ".join(f"{i // 2 + 1}.~{m}" if i % 2 == 0 else m for i, m in enumerate(game)))
    x = load("hw_games_ibm_kingston_engine10_replies4")
    macro("chipTenGames", word[x["games"]]), macro("chipTenWins", word[sum(p == 1 for p in x["points"])]), macro("chipTenSeconds", f"{x['seconds']:.0f}")
    for level, name in ((0, "Zero"), (3, "Three"), (5, "Five"), (10, "Ten"), (20, "Twenty")):
        macro("look" + name, pct(load(f"hw_games_sim1ibm_kingston_engine{level}_replies4")["score"]))
        if level >= 5:
            macro("one" + name, pct(load(f"hw_games_sim1ibm_kingston_engine{level}")["score"]))
    macro("hwPredicted", f"{metered_seconds(l['circuits'] / l['updates'], l['shots'], l['copies']):.1f}"), macro("hwCharged", now(f"{l['seconds'] / l['updates']:.1f}"))
    jobs, total = [], 0
    for label, name in [("Values, CZ \\times 1, 3, 5".replace("\\times 1", "$\\times1$"), f"hw_values_{c}") for c in chips] + [("Games, two-ply search", "hw_games_ibm_kingston"), ("Games, Fairy-Stockfish level 0", "hw_games_ibm_kingston_engine0"), ("Games, Fairy-Stockfish level 10", "hw_games_ibm_kingston_engine10_replies4"), ("Training", f"hw_learn_ibm_kingston_{LEARN}")]:
        if DRAFT and not (R / f"shogi_{name}.json").exists():
            jobs.append(f"{label} & \\texttt{{ibm\\_kingston}} & \\multicolumn{{4}}{{c}}{{{PENDING}}}\\\\\n")
            continue
        d = load(name)
        runs = d.get("runs", [d])
        n, sec = sum(len(r["jobs"]) for r in runs), sum(r["seconds"] for r in runs)
        circuits = sum(len(r["exact"]) for r in runs) if "runs" in d else 4 * d["boards"] if "decisions" in d else d["circuits"]
        copies = runs[0]["layout"][0][0][1] if "layout" in runs[0] else d["copies"]
        jobs.append(f"{label} & \\texttt{{{runs[0]['device'].split(':')[1].split('+')[0]}}} & {n} & {copies} & {circuits:,} & {sec:.0f}\\\\\n".replace("_", "\\_"))
        total += sec
    w = load("witness_ibm_kingston")
    jobs.append(f"Entanglement & \\texttt{{ibm\\_kingston}} & 1 & 20, 5 & {2 * 9 * len(w['theory']):,} & {w['seconds']:.0f}\\\\\n")
    macro("hwMinutes", f"{total / 60:.0f}"), macro("devSim", pct(load("device_main")["log"][-1]["greedy"]["score"]))
    (ROOT / "paper/shogi_jobs.tex").write_text("".join(jobs))
    cal = [("Heron r3, Pittsburgh snapshot", calibration("FakePittsburgh"))]
    cal += [(f"Heron r2, \\texttt{{{c}}}, ".replace("_", "\\_") + json.loads((R / f"calibration_{c}.json").read_text())["date"][:10], json.loads((R / f"calibration_{c}.json").read_text())) for c in chips]
    (ROOT / "paper/shogi_calibration.tex").write_text("".join(
        f"{n} & {100 * c['cz']:.2f}\\% & {100 * c['sx']:.3f}\\% & {100 * c['readout']:.2f}\\% & {1e6 * c['t1']:.0f} \\textmu s & {1e6 * c['t2']:.0f} \\textmu s\\\\\n" for n, c in cal))


def engine_table():
    """Scores against Fairy-Stockfish, an engine we had no part in."""
    d = load("fairy")
    skills = sorted({r["skill"] for r in d})
    at = {(r["player"], r["skill"]): r for r in d}
    names = [("random mover", "Random mover"), ("search 2", "Two-ply material search"), ("untrained", "Untrained ensemble"), ("early", "Early snapshot"),
             ("half-way", "Middle snapshot"), ("trained", "Trained ensemble"), ("trained, Heron noise", "\\quad with Heron noise, 256 shots"),
             ("trained, two plies", "\\quad with two-ply lookahead")]
    (ROOT / "paper/shogi_engine.tex").write_text("".join(
        label + "".join(f" & {100 * at[n, k]['score']:.0f}" for k in skills) + "\\\\\n" for n, label in names))
    macro("engineGames", d[0]["games"]), macro("engineCi", f"{100 * max(r['ci'] for r in d):.0f}")
    macro("engineLowBefore", pct(at["untrained", -20]["score"])), macro("engineLowAfter", pct(at["trained", -20]["score"]))
    macro("engineZeroBefore", pct(at["untrained", 0]["score"])), macro("engineZeroAfter", pct(at["trained", 0]["score"]))
    macro("engineTopAfter", pct(at["trained", 20]["score"]))
    if DRAFT and not (R / "shogi_fairy_chip.json").exists():
        for name in ("ChipBefore", "ChipAfter", "Sim", "Coin"):
            macro("engine" + name, PENDING)
        return
    learned = {r["player"]: r for r in load("fairy_chip") if r["skill"] == -20}
    macro("engineChipBefore", pct(learned["before"]["score"])), macro("engineChipAfter", pct(learned["ibm_kingston"]["score"]) if "ibm_kingston" in learned else PENDING)
    for tag, start in (("Sim", "sim1ibm_kingston"), ("Coin", "coin")):
        v = [r["score"] for n, r in learned.items() if n.startswith(start)]
        macro(f"engine{tag}", f"{100 * min(v):.0f} to {pct(max(v))}")


def rest():
    m = load("magic")
    for name, key in (("Exact", "exact"), ("Half", "pi/2"), ("Quarter", "pi/4"), ("Eighth", "pi/8")):
        macro("cliff" + name, pct(m["games"][key]["search 2"]["score"]))
    macro("magicMean", f"{m['magic']:.1f}"), macro("magicHaar", f"{m['magic_haar']:.1f}"), macro("entMean", f"{m['entanglement']:.2f}")
    assert abs(m["magic_clifford"]) < 1e-4
    parts = [json.loads(f.read_text()) for f in sorted(R.glob("shogi_rules*.json"))]
    assert len({(o["gates"], o["qubits"]) for o in parts}) == 1
    o = parts[0] | {k: sum(x[k] for x in parts) for k in ("positions", "answers", "drop_mates", "wrong", "pyffish_differs")}
    macro("orQubits", o["qubits"]), macro("orWork", o["work"]), macro("orGates", f"{o['gates']:,}"), macro("orPositions", f"{o['positions']:,}")
    macro("orAnswers", f"{o['answers'] / 1e6:.1f}"), macro("orDrops", f"{o['drop_mates']:,}"), macro("orToffoli", f"{o['toffolis'] / 1e6:.1f}")
    assert o["wrong"] == o["pyffish_differs"] == 0
    net = primed()
    macro("nParams", f"{net.W[0].size + net.c[0].size:,}".replace(",", "{,}"))
    s = metered_seconds(35 * net.members, 256, 19)
    macro("moveSeconds", f"{s:.1f}"), macro("gameMinutes", f"{30 * s / 60:.1f}"), macro("shotCost", f"{256 * 0.27 / 19:.1f}")


def sentences():
    """Statements that lean on several numbers. The assertions hold each of them to the data."""
    at = lambda name, key: {r[key]: r for r in load(name)}
    s = lambda r, k="search 2": r[k]["score"]
    n, k = at("noise", "noise"), at("shots", "shots")
    same = [(load("priming")[-1]["search 2"], 1000), (s(n[0]), n[0]["search 2"]["games"]), (s(k[0]), k[0]["search 2"]["games"]),
            (load("magic")["games"]["exact"]["search 2"]["score"], 400), (load("evidence")["games"]["trained circuit"]["score"], 800)]
    macro("exactGames", f"{sum(g for _, g in same):,}"), macro("exactPool", pct(sum(x * g for x, g in same) / sum(g for _, g in same)))
    macro("exactList", ", ".join(pct(x) for x, _ in same[:-1]) + " and " + pct(same[-1][0]))
    assert s(n[1]) > .75 and s(n[10]) > .75 and s(n[100]) < .1
    macro("noiseSentence", f"With the error rates of a Heron QPU scaled by factors from 0 to 10, the score against the two-ply search decreases from {pct(s(n[0]))} to {pct(s(n[10]))}, each $\\pm$ 4. The {pct(s(n[0]))} result reflects sampling variance, since the noiseless ensemble averages {MACROS['exactPool']} over all matches. Noise in this range therefore costs at most a few percentage points. At a factor of 30 the score is {pct(s(n[30]))}, and at a factor of 100 it is {pct(s(n[100]))}, comparable to random bits.")
    assert abs(s(k[64]) - s(k[1024])) < .08
    macro("shotsSentence", f"The score against the two-ply search is {pct(s(k[4]))} with 4 shots per circuit, {pct(s(k[64]))} with 64 and {pct(s(k[1024]))} with 1024, so additional shots beyond about 64 do not improve play measurably.")
    r = load("replies")
    macro("replySentence", f"In simulation, this two-ply lookahead scores {pct(r['one ply']['score'])} against the same ensemble with one-ply lookahead and {pct(r['search 3']['score'])} against the three-ply search.")
    o = [x["score"] for x in load("openings")]
    macro("openingsSentence", f"The score against the two-ply search varies between {pct(min(o))} and {pct(max(o))} for games that start after 0 to 12 random plies.")
    macro("fairySentence", f"At level 20 the ensemble scores {MACROS['engineTopAfter']}.")
    macro("trainMinutes", 35)
    M = MACROS
    macro("hwValuesSentence", f"With {M['hwShots']} shots per circuit the measured values have a correlation of {M['hwRealCorr']} with the exact ones and a slope of {M['hwRealSlope']}. The r.m.s.\\ error is {M['hwRealRms']}, compared with {M['hwRealShotNoise']} expected from shot noise alone and {M['hwSimRms']} predicted by the simulation. When every CZ gate is replaced by five, the slope decreases to {M['hwRealSlopeFive']}, compared with {M['hwSimSlopeFive']} in simulation.")
    macro("hwGamesSentence", f"It scored {M['hwRealScore']} $\\pm$ {M['hwRealScoreCi']}, compared with {M['hwSimScore']} $\\pm$ {M['hwSimScoreCi']} in simulation. The selected move agrees with that of the exact ensemble in {M['hwRealSame']} of {M['hwDecisions']} decisions, and the average value loss is {M['hwRealRegret']} per move.")
    if MACROS["hwDuel"] == PENDING:
        macro("hwLearnSentence", PENDING)
    else:
        l, engine = load(f"hw_learn_ibm_kingston_{LEARN}"), {r["player"]: r for r in load("fairy_chip")}
        kin = {"coin": [], "sim1ibm_kingston": []}
        for name, r in engine.items():
            kin.setdefault(name.split("_seed")[0], []).append(r["score"])
        assert min(l["after"][k]["score"] for k in ("random", "greedy")) > .6 and l["after"]["greedy"]["score"] > l["before"]["greedy"]["score"] + .2
        assert engine["ibm_kingston"]["score"] - engine["ibm_kingston"]["ci"] > max(kin["coin"] + kin["before"]) and s(l["after"]) < .1
        assert min(kin["sim1ibm_kingston"]) < engine["ibm_kingston"]["score"] < max(kin["sim1ibm_kingston"])
        macro("hwLearnSentence", f"With random bits the score against the greedy opponent ends at {M['hwCoinGreedy']}, no higher than its initial value of {M['hwBeforeGreedy']}. The QPU-trained circuit improves from {M['hwBeforeGreedy']} to {M['hwAfterGreedy']} against the greedy opponent and from {M['hwBeforeRandom']} to {M['hwAfterRandom']} against the random mover. It scores {M['hwDuel']} against the untrained circuit and {M['engineChipAfter']} against Fairy-Stockfish at level $-20$, up from {M['engineChipBefore']}. The three simulated runs vary widely (Table~\\ref{{tab:hw}}). The hardware result lies slightly above their range against the greedy opponent and within it against the other opponents, and a single hardware run does not permit a comparison between the QPU and its simulation. The absolute playing strength remains low: the circuit scores {pct(s(l['after']))} against the two-ply search, compared with {pct(s(l['before']))} before training.")
    arms = {}
    for line in (R / "shogi_arms.jsonl").read_text().splitlines():
        x = json.loads(line)
        arms.setdefault(x["arm"], []).append(x["log"][-1]["search 2"])
    say = lambda a: (pct(np.mean(arms[a])) + (f" ({', '.join(f'{100 * v:.0f}' for v in arms[a])})" if len(arms[a]) > 1 else "")) if a in arms else PENDING
    assert min(arms["linear"] + arms["tanh layer"]) > max(arms["circuit"]) and min(arms["1 layer"]) > max(arms["circuit"])
    assert min(arms["no CZ"]) < max(arms["circuit"]) and all(min(arms[a]) < max(arms["circuit"]) for a in ("2 qubits", "4 qubits", "8 qubits", "ensemble 2", "ensemble 4"))
    assert min(arms["dephased"]) > max(arms["circuit"])
    macro("entangleSentence", f"The coherent circuit scores {say('circuit')}, where the numbers in parentheses are the individual runs. Without CZ gates the score is {say('no CZ')}, a difference that is not significant with three runs. The dephased model, in which each qubit reduces to a classical bit with learned flip probabilities, scores {say('dephased')}. A neural network with one tanh layer in place of the circuit and the same input table scores {say('tanh layer')}, and a linear function of the features {say('linear')}. At these settings every run of the three classical models outperforms every run of the coherent circuit.")
    macro("sizeSentence", f"Circuits with two, four and eight qubits score {say('2 qubits')}, {say('4 qubits')} and {say('8 qubits')}, which is within the variation between runs. A circuit with one layer scores {say('1 layer')}, higher than any run with three layers. Larger circuits do not improve play at these settings.")
    macro("ensembleSentence", f"Ensembles of two and four circuits score {say('ensemble 2')} and {say('ensemble 4')}, which is not a clear improvement over a single circuit at this training length.")
    if DRAFT:
        macro("pending", r"\textcolor{red}{[pending]}")


if __name__ == "__main__":
    overview_figure(), oracle_figure(), weights_figure(), circuit_figure(), stream_figure(), learning_figure(), arms_figure(), coherence_figure(), noise_figure(), device_figure(), relearn_figure(), replay(), quantum_figure(), memory_figure(), hardware_figure(), engine_table(), evidence_figure(), rest()
    sentences()
    used = set(re.findall(r"\\([a-zA-Z]+)", (ROOT / "paper/minishogi.tex").read_text() + " ".join(MACROS.values())))
    (ROOT / "paper/shogi_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MACROS.items()) if k in used))
    print(len(MACROS), "numbers; unused:", sorted(set(MACROS) - used))
