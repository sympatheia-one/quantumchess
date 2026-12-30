"""Show two quantum brains playing: live in the terminal, or as a self-contained HTML replay."""
from __future__ import annotations

import json
from dataclasses import asdict
from importlib.resources import files

import chess

GLYPH = {"p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚"}


def terminal(board: chess.Board, ply, number: int, white: str, black: str, color: bool = True) -> str:
    """The position after `ply`, with the measured distribution beside it."""
    move = chess.Move.from_uci(ply.uci)
    mover = white if number % 2 else black
    side = [f"{(number + 1) // 2}{'.' if number % 2 else '...'} {ply.san}   ({mover})",
            f"accepted samples: {ply.accepted}   shots: {ply.shots}", ""]
    for c in ply.candidates[:5]:
        bar = "█" * max(1, round(c["p"] * 24))
        side.append(f"{c['move']:5s} {bar:<24s} {c['p']:5.0%}{'' if c['legal'] else '  ILLEGAL'}")
    if ply.illegal:
        side.append(f"rejected by the arbiter: {', '.join(ply.illegal)}" + ("; arbiter moved" if ply.forced else ""))
    rows = []
    for r in range(7, -1, -1):
        row = f"{r + 1} "
        for f in range(8):
            sq = chess.square(f, r)
            piece = board.piece_at(sq)
            text = f" {GLYPH[piece.symbol().lower()] if piece else ' '} "
            if color:
                bg = 143 if sq in (move.from_square, move.to_square) else (152 if (f + r) % 2 else 66)
                fg = 231 if piece and piece.color else 16
                text = f"\x1b[48;5;{bg}m\x1b[38;5;{fg}m{text}\x1b[0m"
            elif piece:
                text = f" {piece.symbol()} "
            elif not piece:
                text = " . "
            row += text
        rows.append(row + "   " + (side[7 - r] if 7 - r < len(side) else ""))
    return "\n".join([*rows, "   " + "  ".join("abcdefgh"), *("   " + s for s in side[8:])])


def html(games, path, *, title: str = "Noise vs quantum chess", study: dict | None = None) -> None:
    """Write a single-file replay. `study` adds the noise charts below the board."""
    data = {"games": [g if isinstance(g, dict) else asdict(g) for g in games], "study": study}
    page = files("quantumchess").joinpath("data/viewer.html").read_text()
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    page = page.replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;")).replace("/*DATA*/null", blob)
    with open(path, "w") as fh:
        fh.write(page)
