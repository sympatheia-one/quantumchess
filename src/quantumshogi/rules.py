"""Minishogi (5 x 5 shogi) in plain Python.

The board is stored from the point of view of the side to move, which always moves up the ranks, so one set of
rules serves both players. Squares are 5*rank + file. Pieces 1..10 belong to the side to move, 11..20 to the
opponent. Text uses the board as the first player sees it: files a-e, ranks 1-5, `b1b2`, `c4b5+` (promote), `P@c3` (drop).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

P, S, G, B, R, K, PP, PS, PB, PR = range(1, 11)
LETTERS = ".PSGBRKPSBR"
HAND = (P, S, G, B, R)
PROMOTE = {P: PP, S: PS, B: PB, R: PR}
DEMOTE = {PP: P, PS: S, PB: B, PR: R}
DIAG, ORTH = ((1, -1), (1, 1), (-1, -1), (-1, 1)), ((1, 0), (0, -1), (0, 1), (-1, 0))
GOLD = (*ORTH, (1, -1), (1, 1))
STEPS = {P: ((1, 0),), S: (*DIAG, (1, 0)), G: GOLD, K: DIAG + ORTH, PP: GOLD, PS: GOLD, PB: ORTH, PR: DIAG, B: (), R: ()}
SLIDES = {B: DIAG, PB: DIAG, R: ORTH, PR: ORTH}
START = (K, G, S, B, R, P, *[0] * 13, P + 10, R + 10, B + 10, S + 10, G + 10, K + 10)


@dataclass(frozen=True, order=True)
class Move:
    frm: int                    # 0..24, or 25 + i to drop HAND[i]
    to: int
    promote: bool = False


@dataclass(frozen=True)
class Position:
    """One position; immutable, so it can be a dictionary key."""
    board: tuple = START
    hands: tuple = ((0,) * 5, (0,) * 5)     # side to move first
    side: int = 0                           # 0: first player to move

    # -- rules ------------------------------------------------------------------------------------
    def attacks(self, frm: int):
        """Squares attacked by the piece on `frm`, whoever owns it."""
        c = self.board[frm]
        sign, kind = (1, c) if c <= 10 else (-1, c - 10)
        r, f = divmod(frm, 5)
        for steps, reach in ((STEPS[kind], 1), (SLIDES.get(kind, ()), 4)):
            for dr, df in steps:
                for k in range(1, reach + 1):
                    rr, ff = r + sign * k * dr, f + sign * k * df
                    if not (0 <= rr < 5 and 0 <= ff < 5):
                        break
                    yield 5 * rr + ff
                    if self.board[5 * rr + ff]:
                        break

    def attacked(self, by_opponent: bool) -> set:
        return {t for s, c in enumerate(self.board) if c and (c > 10) == by_opponent for t in self.attacks(s)}

    @cached_property
    def in_check(self) -> bool:
        return self.board.index(K) in self.attacked(True)

    def _candidates(self):
        for s, c in enumerate(self.board):
            if 1 <= c <= 10:
                for t in self.attacks(s):
                    if not 1 <= self.board[t] <= 10:
                        if c in PROMOTE and (t >= 20 or s >= 20):
                            yield Move(s, t, True)
                        if not (c == P and t >= 20):
                            yield Move(s, t)
        for i, n in enumerate(self.hands[0]):
            for t in range(25) if n else ():
                if not self.board[t] and not (i == 0 and (t >= 20 or P in self.board[t % 5::5])):
                    yield Move(25 + i, t)

    def _legal(self, m: Move) -> bool:
        after = self.push(m)
        if after.board.index(K + 10) in after.attacked(False):      # my king, seen by the opponent
            return False
        return not (m.frm == 25 and after.in_check and not after.legal_moves)       # no mate by dropping a pawn

    @cached_property
    def legal_moves(self) -> tuple:
        return tuple(m for m in self._candidates() if self._legal(m))

    def push(self, m: Move) -> "Position":
        """Play a move and turn the board round."""
        b, mine = list(self.board), list(self.hands[0])
        if m.frm >= 25:
            mine[m.frm - 25] -= 1
            piece = HAND[m.frm - 25]
        else:
            piece, b[m.frm] = b[m.frm], 0
            if b[m.to]:
                kind = b[m.to] - 10
                mine[HAND.index(DEMOTE.get(kind, kind))] += 1
        b[m.to] = PROMOTE[piece] if m.promote else piece
        return Position(tuple(0 if not c else c + 10 if c <= 10 else c - 10 for c in reversed(b)),
                        (self.hands[1], tuple(mine)), 1 - self.side)

    # -- text -------------------------------------------------------------------------------------
    def uci(self, m: Move) -> str:
        def name(s):
            r, f = divmod(24 - s if self.side else s, 5)
            return f"{'abcde'[f]}{r + 1}"
        return f"{LETTERS[HAND[m.frm - 25]]}@{name(m.to)}" if m.frm >= 25 else name(m.frm) + name(m.to) + "+" * m.promote

    def parse(self, text: str) -> Move:
        for m in self.legal_moves:
            if self.uci(m).lower() == text.strip().lower():
                return m
        raise ValueError(f"{text!r} is not a legal move")

    def absolute(self) -> tuple[tuple, tuple]:
        """(board, hands) as the first player sees them, first player's pieces 1..10."""
        if not self.side:
            return self.board, self.hands
        return tuple(0 if not c else c + 10 if c <= 10 else c - 10 for c in reversed(self.board)), self.hands[::-1]

    @property
    def fen(self) -> str:
        b, h = self.absolute()
        rows = []
        for r in range(4, -1, -1):
            row, gap = "", 0
            for c in b[5 * r:5 * r + 5]:
                if not c:
                    gap += 1
                    continue
                kind = c - 10 if c > 10 else c
                row += (str(gap) if gap else "") + "+" * (kind > K) + (LETTERS[kind].lower() if c > 10 else LETTERS[kind])
                gap = 0
            rows.append(row + (str(gap) if gap else ""))
        hand = "".join(LETTERS[p] * n for p, n in zip(HAND, h[0])) + "".join(LETTERS[p].lower() * n for p, n in zip(HAND, h[1]))
        return f"{'/'.join(rows)}[{hand or '-'}] {'bw'[1 - self.side]} 0 1"


@dataclass
class Game:
    """A position with its history. Fourfold repetition loses for the first player, or for whoever kept giving check."""
    positions: list = field(default_factory=lambda: [Position()])
    moves: list = field(default_factory=list)

    @property
    def now(self) -> Position:
        return self.positions[-1]

    def push(self, m: Move) -> None:
        self.positions.append(self.now.push(m))
        self.moves.append(m)

    def repetition(self, after: Position | None = None) -> int | None:
        """+1/-1 for the side to move in the last position if it has now occurred four times, else None."""
        line = self.positions + ([after] if after else [])
        last = line[-1]
        seen = [i for i in range(len(line) - 1, -1, -2) if line[i] == last]
        if len(seen) < 4:
            return None
        first = seen[-1]
        if all(p.in_check for p in line[first + 2::2]):         # the side that just moved kept checking
            return 1
        if all(p.in_check for p in line[first + 1:-1:2]):       # the side to move did
            return -1
        return 1 if last.side else -1

    def result(self) -> int | None:
        """+1 if the first player has won, -1 if the second has, None while the game goes on."""
        v = self.repetition()
        if v is None and not self.now.legal_moves:
            v = -1
        return None if v is None else -v if self.now.side else v


def parse_fen(fen: str) -> Position:
    rows, turn = fen.split()[:2]
    rows, _, hand = rows.partition("[")
    board = [0] * 25
    for r, row in zip(range(4, -1, -1), rows.split("/")):
        f = plus = 0
        for ch in row:
            if ch == "+":
                plus = 1
            elif ch.isdigit():
                f += int(ch)
            else:
                kind = LETTERS.index(ch.upper())
                board[5 * r + f] = (PROMOTE[kind] if plus else kind) + 10 * ch.islower()
                f, plus = f + 1, 0
    hands = tuple(tuple(sum(c == (LETTERS[p] if up else LETTERS[p].lower()) for c in hand) for p in HAND) for up in (True, False))
    pos = Position(tuple(board), hands, 0)
    if turn == "w":
        return pos
    b, h = replace(pos, side=1).absolute()
    return Position(b, h, 1)
