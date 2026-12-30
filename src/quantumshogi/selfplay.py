"""Learning from self-play, compiled with Numba. Everything here is ordinary Python on numpy arrays.

A position is an int8 array of 36: the board (25), my hand (5), the opponent's hand (5) and who is to move (1). The rules and
the circuit are the ones in rules.py and net.py, written as loops; the tests compare the two.

The method is approximate value iteration (Boige et al., arXiv:2609.09094):
    play with the current circuit, now and then at random;
    the target for a position is the best value one move ahead, seen from the other side: max over moves of -V(next);
    pull the circuit towards the targets; repeat.
Nobody tells it what a piece is worth. The only fixed values are win and loss.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .net import FEATURES, Net
from .rules import SLIDES, STEPS, Move, Position

FAST = {"contract", "reassoc", "nsz"}       # not "arcp"/"afn": approximate square roots of tiny numbers give NaN in Adam
jit = njit(cache=True, fastmath=FAST, nogil=True)
pjit = njit(cache=True, fastmath=FAST, parallel=True)

ACTIVE = 13
DIRS = ((1, -1), (1, 0), (1, 1), (0, -1), (0, 1), (-1, -1), (-1, 0), (-1, 1))       # DIRS[7 - d] is the opposite of DIRS[d]
STEP = np.array([[k > 0 and d in STEPS[k] for d in DIRS] for k in range(11)])
SLIDE = np.array([[d in SLIDES.get(k, ()) for d in DIRS] for k in range(11)])
RAY = np.full((25, 8, 5), -1, np.int64)                                             # squares seen from s in direction d
for _s in range(25):
    for _d, (_r, _f) in enumerate(DIRS):
        for _k in range(1, 5):
            r, f = _s // 5 + _k * _r, _s % 5 + _k * _f
            if 0 <= r < 5 and 0 <= f < 5:
                RAY[_s, _d, _k - 1] = 5 * r + f
PROMOTE = np.array([0, 7, 8, 3, 9, 10, 6, 7, 8, 9, 10])
DEMOTE = np.array([0, 1, 2, 3, 4, 5, 6, 1, 2, 4, 5])
WORTH = np.array([0, 1, 5, 6, 8, 10, 0, 4, 6, 11, 13], float)                       # for the material-counting opponents only
IN_HAND = np.array([1.2, 5.5, 6.5, 9, 11])
START = np.array([*Position().board, *[0] * 11], np.int8)


def pack(p: Position) -> np.ndarray:
    return np.array([*p.board, *p.hands[0], *p.hands[1], p.side], np.int8)


# -- random numbers: one xorshift state per game, so results do not depend on the number of threads -----------------
@jit
def rand(r):
    x = r[0]
    x ^= x << np.uint64(13)
    x ^= x >> np.uint64(7)
    x ^= x << np.uint64(17)
    r[0] = x
    return (x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


def seeds(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(1, 2 ** 63, (n, 1), dtype=np.uint64)


# -- rules ----------------------------------------------------------------------------------------------------------
@jit
def attacked(s, sq, by_opponent):
    for d in range(8):
        toward = d if by_opponent else 7 - d
        for k in range(4):
            t = RAY[sq, d, k]
            if t < 0:
                break
            c = s[t]
            if c:
                if (c > 10) == by_opponent:
                    kind = c - 10 if c > 10 else c
                    if SLIDE[kind, toward] or (k == 0 and STEP[kind, toward]):
                        return True
                break
    return False


@jit
def where(s, piece):
    for i in range(25):
        if s[i] == piece:
            return i
    return -1


@jit
def step(s, frm, to, promote):
    """Play a move and turn the board round."""
    q = np.empty(36, np.int8)
    captured, piece = s[to], (frm - 24 if frm >= 25 else s[frm])
    for i in range(25):
        c = s[24 - i]
        q[i] = 0 if c == 0 else (c - 10 if c > 10 else c + 10)
    if frm < 25:
        q[24 - frm] = 0
    q[24 - to] = (PROMOTE[piece] if promote else piece) + 10
    for i in range(5):
        q[25 + i], q[30 + i] = s[30 + i], s[25 + i]
    if captured:
        q[29 + DEMOTE[captured - 10]] += 1
    if frm >= 25:
        q[30 + frm - 25] -= 1
    q[35] = 1 - s[35]
    return q


@jit
def candidates(s, out):
    """Moves by geometry only; king safety is checked later."""
    n = 0
    for f in range(25):
        c = s[f]
        if c < 1 or c > 10:
            continue
        for d in range(8):
            if not (STEP[c, d] or SLIDE[c, d]):
                continue
            for k in range(4 if SLIDE[c, d] else 1):
                t = RAY[f, d, k]
                if t < 0 or 1 <= s[t] <= 10:
                    break
                if PROMOTE[c] != c and (t >= 20 or f >= 20):
                    out[n, 0], out[n, 1], out[n, 2] = f, t, 1
                    n += 1
                if not (c == 1 and t >= 20):
                    out[n, 0], out[n, 1], out[n, 2] = f, t, 0
                    n += 1
                if s[t]:
                    break
    for i in range(5):
        if s[25 + i]:
            for t in range(20 if i == 0 else 25):
                if s[t]:
                    continue
                if i == 0 and (s[t % 5] == 1 or s[t % 5 + 5] == 1 or s[t % 5 + 10] == 1 or s[t % 5 + 15] == 1):
                    continue
                out[n, 0], out[n, 1], out[n, 2] = 25 + i, t, 0
                n += 1
    return n


@jit
def leaves_king(q):
    """After a move, seen by the opponent: can they take the king that just moved?"""
    return attacked(q, where(q, 16), False)


@jit
def can_answer(s):
    """Any legal reply, ignoring the rule about mating pawn drops (it cannot matter for a reply to check)."""
    out = np.empty((256, 3), np.int64)
    for i in range(candidates(s, out)):
        if not leaves_king(step(s, out[i, 0], out[i, 1], out[i, 2])):
            return True
    return False


@jit
def in_check(s):
    return attacked(s, where(s, 6), True)


@jit
def legal(s, out):
    """Fill `out` with legal moves (from, to, promote) and return their number."""
    n = 0
    for i in range(candidates(s, out)):
        f, t, p = out[i, 0], out[i, 1], out[i, 2]
        q = step(s, f, t, p)
        if leaves_king(q) or (f == 25 and in_check(q) and not can_answer(q)):
            continue
        out[n, 0], out[n, 1], out[n, 2] = f, t, p
        n += 1
    return n


def legal_moves(p: Position) -> list[Move]:
    out = np.empty((256, 3), np.int64)
    return [Move(int(f), int(t), bool(q)) for f, t, q in out[:legal(pack(p), out)]]


@jit
def key(s):
    h = np.uint64(1469598103934665603)
    for i in range(36):
        h = (h ^ np.uint64(s[i])) * np.uint64(1099511628211)
    return h ^ (h >> np.uint64(29))


@jit
def repetition(keys, checks, n, q):
    """Value for the side to move in q if q ends the game as the fourth occurrence, else 2. keys[0..n] is the game so far."""
    h, seen, first = key(q), 0, -1
    for i in range(n - 1, -1, -2):
        if keys[i] == h:
            seen, first = seen + 1, i
    if seen < 3:
        return 2
    mover, other = in_check(q), True
    for i in range(first + 2, n + 1, 2):
        mover = mover and checks[i]
    for i in range(n, first, -2):
        other = other and checks[i]
    return 1 if mover else -1 if other else (-1 if q[35] == 0 else 1)


@jit
def features(s, rows):
    kf, ef = where(s, 6) % 5, where(s, 16) % 5
    flip, n = kf > 2 or (kf == 2 and ef > 2), 0
    for i in range(25):
        c = s[i]
        if c:
            place = i // 5 * 5 + 4 - i % 5 if flip else i
            rows[n] = 80 * place + 4 * (c - 1) + 2 * attacked(s, i, c <= 10) + attacked(s, i, c > 10)
            n += 1
    for side in range(2):
        for i in range(5):
            for j in range(s[25 + 5 * side + i]):
                rows[n] = 2000 + 10 * side + 2 * i + j
                n += 1
    rows[n] = FEATURES - 1
    return n + 1


# -- the circuit ----------------------------------------------------------------------------------------------------
# kind 0: the circuit; 1: without CZ; 2: a classical tanh layer; 3: linear. All read tables of the same size.
# kind -1: the circuit with every qubit dephased after every layer. RZ and CZ then do nothing, and each qubit is a classical bit
# that flips with probability sin^2(angle / 2) per layer, so P(0) - P(1) of a qubit is the product of the cosines of its RY angles.
@jit
def ry(re, im, q, t):
    c, s, h = np.cos(t / 2), np.sin(t / 2), 1 << q
    for i in range(0, len(re), 2 * h):
        for j in range(i, i + h):
            a, b, x, y = re[j], re[j + h], im[j], im[j + h]
            re[j], re[j + h], im[j], im[j + h] = c * a - s * b, s * a + c * b, c * x - s * y, s * x + c * y


@jit
def rz(re, im, q, t):
    c, s, h = np.cos(t / 2), np.sin(t / 2), 1 << q
    for i in range(0, len(re), 2 * h):
        for j in range(i, i + h):
            a, b, x, y = re[j], re[j + h], im[j], im[j + h]
            re[j], im[j], re[j + h], im[j + h] = c * a + s * x, c * x - s * a, c * b - s * y, c * y + s * b


@jit
def cz_line(re, im):
    for i in range(len(re)):
        x, odd = i & (i >> 1), False
        while x:
            odd, x = not odd, x & (x - 1)
        if odd:
            re[i], im[i] = -re[i], -im[i]


SIGN = np.array([-1.0 if bin(i & i >> 1).count("1") % 2 else 1.0 for i in range(256)])     # all CZ gates of a line


@jit
def ry_all(re, im, q, a, way):
    """RY on qubit q of every circuit in a batch; re, im: [2**n, batch], a: one angle per circuit."""
    c, s, h = np.cos(a / 2), way * np.sin(a / 2), 1 << q
    for i in range(0, len(re), 2 * h):
        for j in range(i, i + h):
            for part in (re, im):
                lo, hi = part[j], part[j + h]
                for b in range(len(c)):
                    u, v = lo[b], hi[b]
                    lo[b], hi[b] = c[b] * u - s[b] * v, s[b] * u + c[b] * v


@jit
def phases(a, kind, pr, pi):
    """The diagonal of a whole layer: RZ on every qubit, then CZ along the line. a: [n, batch]."""
    n, B = a.shape
    for b in range(B):
        t = 0.0
        for q in range(n):
            t -= 0.5 * a[q, b]
        pr[0, b], pi[0, b] = np.cos(t), np.sin(t)
    size = 1
    for q in range(n):
        c, s = np.cos(a[q]), np.sin(a[q])
        for i in range(size):
            for b in range(B):
                pr[size + i, b], pi[size + i, b] = c[b] * pr[i, b] - s[b] * pi[i, b], s[b] * pr[i, b] + c[b] * pi[i, b]
        size *= 2
    if kind == 0:
        for i in range(size):
            if SIGN[i] < 0:
                for b in range(B):
                    pr[i, b], pi[i, b] = -pr[i, b], -pi[i, b]


@jit
def turn(re, im, pr, pi, way):
    for i in range(re.shape[0]):
        for b in range(re.shape[1]):
            x, y = re[i, b], im[i, b]
            re[i, b], im[i, b] = pr[i, b] * x - way * pi[i, b] * y, way * pi[i, b] * x + pr[i, b] * y


@jit
def run(a, n, layers, kind, re, im):
    """State vectors of a batch of circuits. a: [angles, batch]; re, im: [2**n, batch]."""
    pr, pi = np.empty(re.shape), np.empty(re.shape)
    re[:] = 0
    im[:] = 0
    re[0] = 1
    for l in range(layers + 1):
        for q in range(n):
            ry_all(re, im, q, a[2 * n * l + q], 1.0)
        if l < layers:
            phases(a[2 * n * l + n:2 * n * (l + 1)], kind, pr, pi)
            turn(re, im, pr, pi, 1.0)


@jit
def dephased(a, n, layers, z, p):
    """z: [n, batch], P(0) - P(1) of every qubit; p: [2**n, batch], the bitstring probabilities, a product over the qubits."""
    z[:], p[:] = 1.0, 1.0
    for q in range(n):
        for l in range(layers + 1):
            z[q] *= np.cos(a[2 * n * l + q])
        for i in range(len(p)):
            p[i] *= 0.5 * (1 + (1 - 2.0 * (i >> q & 1)) * z[q])


# -- six classical bits as the memory of the stream ------------------------------------------------------------------
# kind -1 dephases the qubits after every layer, when the pieces have been added up already. The next two models have to
# add with the memory itself: the pieces arrive one by one and change six bits, and nothing else is remembered.
#   kind -2: bit q flips with probability sin^2(w/2), w the RY angle of the piece. This is the streamed circuit with every
#            qubit dephased after every small rotation.
#   kind -3: any update of a single bit. A piece turns 0 into 1 with probability sin^2(w/2) and 1 into 0 with
#            probability sin^2(w'/2); `layers` passes over the pieces.
@jit
def remember(W, rows, m, n, layers, kind, z):
    """z[q] = P(0) - P(1) of every bit after the stream."""
    z[:] = 1.0
    for l in range(layers + (kind == -2)):
        for i in range(m):
            w = W[rows[i]]
            for q in range(n):
                if kind == -2:
                    z[q] *= np.cos(w[2 * n * l + q])
                else:
                    up, down = np.sin(w[2 * n * l + q] / 2) ** 2, np.sin(w[2 * n * l + n + q] / 2) ** 2
                    z[q] = z[q] * (1 - up - down) + down - up


@jit
def remember_gradients(W, rows, c, n, layers, kind, da, dc):
    """Value of one board, with derivatives by every table entry used, da[piece, angle], and by score."""
    m, steps = len(rows), len(rows) * (layers + (kind == -2))
    before, z = np.empty((steps + 1, n)), np.ones(n)
    before[0], da[:], t = 1.0, 0.0, 0
    for l in range(steps // m):
        for i in range(m):
            for q in range(n):
                if kind == -2:
                    z[q] *= np.cos(W[rows[i], 2 * n * l + q])
                else:
                    up, down = np.sin(W[rows[i], 2 * n * l + q] / 2) ** 2, np.sin(W[rows[i], 2 * n * l + n + q] / 2) ** 2
                    z[q] = z[q] * (1 - up - down) + down - up
            t += 1
            before[t] = z
    v, back = 0.0, np.zeros(n)
    for i in range(1 << n):
        p = 1.0
        for q in range(n):
            p *= 0.5 * (1 + (1 - 2.0 * (i >> q & 1)) * z[q])
        dc[i] = p
        v += c[i] * p
        for q in range(n):
            x = 0.5 * (1 - 2.0 * (i >> q & 1))
            for o in range(n):
                if o != q:
                    x *= 0.5 * (1 + (1 - 2.0 * (i >> o & 1)) * z[o])
            back[q] += c[i] * x
    for l in range(steps // m - 1, -1, -1):
        for i in range(m - 1, -1, -1):
            t -= 1
            for q in range(n):
                k, was = 2 * n * l + q, before[t, q]
                if kind == -2:
                    da[i, k] = -np.sin(W[rows[i], k]) * was * back[q]
                    back[q] *= np.cos(W[rows[i], k])
                else:
                    da[i, k] = -(was + 1) * back[q] * np.sin(W[rows[i], k]) / 2
                    da[i, k + n] = (1 - was) * back[q] * np.sin(W[rows[i], k + n]) / 2
                    back[q] *= 1 - np.sin(W[rows[i], k] / 2) ** 2 - np.sin(W[rows[i], k + n] / 2) ** 2
    return v


@jit
def exact_values(a, c, n, layers, kind):
    """Noise-free values of a batch. a: [angles, batch]; c: [scores, batch]."""
    A, B = a.shape
    v = np.zeros(B)
    if kind >= 2:
        for k in range(A):
            for b in range(B):
                v[b] += c[k, b] * (np.tanh(a[k, b]) if kind == 2 else a[k, b])
        return np.tanh(v + c[A])
    re, im = np.empty((1 << n, B)), np.empty((1 << n, B))
    if kind < 0:
        dephased(a, n, layers, im, re)
        for i in range(1 << n):
            v += c[i] * re[i]
        return v
    run(a, n, layers, kind, re, im)
    for i in range(1 << n):
        for b in range(B):
            v[b] += c[i, b] * (re[i, b] ** 2 + im[i, b] ** 2)
    return v


@jit
def gradients(a, c, n, layers, kind, da, dc):
    """Values of a batch of circuits, with derivatives by angle and by score (the numbers parameter shifts give).
    a, da: [angles, batch]; c: [scores], shared; dc: [scores, batch]."""
    A, B = a.shape
    v = np.zeros(B)
    if kind >= 2:
        v += c[A]
        for k in range(A):
            for b in range(B):
                dc[k, b] = np.tanh(a[k, b]) if kind == 2 else a[k, b]
                v[b] += c[k] * dc[k, b]
        v = np.tanh(v)
        s = 1 - v * v
        for k in range(A):
            for b in range(B):
                da[k, b] = s[b] * c[k] * (1 - dc[k, b] ** 2 if kind == 2 else 1.0)
                dc[k, b] *= s[b]
        dc[A] = s
        return v
    D = 1 << n
    if kind < 0:
        z, part = np.empty((D, B)), np.empty((D, B))
        dephased(a, n, layers, z, part)
        dc[:] = part
        da[:] = 0
        for i in range(D):
            v += c[i] * dc[i]
        for q in range(n):
            slope = np.zeros(B)                     # dV / dz of this qubit: the product without its own factor
            for i in range(D):
                for b in range(B):
                    x = 1.0
                    for o in range(n):
                        if o != q:
                            x *= 0.5 * (1 + (1 - 2.0 * (i >> o & 1)) * z[o, b])
                    slope[b] += c[i] * x * 0.5 * (1 - 2.0 * (i >> q & 1))
            for l in range(layers + 1):
                for b in range(B):
                    x = -np.sin(a[2 * n * l + q, b])
                    for o in range(layers + 1):
                        if o != l:
                            x *= np.cos(a[2 * n * o + q, b])
                    da[2 * n * l + q, b] = slope[b] * x
        return v
    re, im, lr, li = np.empty((D, B)), np.empty((D, B)), np.empty((D, B)), np.empty((D, B))
    pr, pi, z = np.empty((D, B)), np.empty((D, B)), np.empty((D, B))
    run(a, n, layers, kind, re, im)
    for i in range(D):
        for b in range(B):
            dc[i, b] = re[i, b] ** 2 + im[i, b] ** 2
            v[b] += c[i] * dc[i, b]
            lr[i, b], li[i, b] = c[i] * re[i, b], c[i] * im[i, b]
    da[:] = 0
    for l in range(layers, -1, -1):                 # walk back through the circuit
        if l < layers:
            k = 2 * n * l + n
            for i in range(D):
                for b in range(B):
                    z[i, b] = lr[i, b] * im[i, b] - li[i, b] * re[i, b]
                for q in range(n):
                    sign, g = 1.0 - 2.0 * (i >> q & 1), da[k + q]
                    for b in range(B):
                        g[b] += sign * z[i, b]
            phases(a[k:k + n], kind, pr, pi)
            turn(re, im, pr, pi, -1.0)
            turn(lr, li, pr, pi, -1.0)
        for q in range(n):
            k, h = 2 * n * l + q, 1 << q
            g = da[k]
            for i in range(0, D, 2 * h):
                for j in range(i, i + h):
                    for b in range(B):
                        g[b] += lr[j + h, b] * re[j, b] + li[j + h, b] * im[j, b] - lr[j, b] * re[j + h, b] - li[j, b] * im[j + h, b]
            ry_all(re, im, q, a[k], -1.0)
            ry_all(lr, li, q, a[k], -1.0)
    return v


def value_and_gradient(a, c, n, layers, kind, da, dc):
    """One circuit; a convenience for tests."""
    x, y = np.empty((len(a), 1)), np.empty((len(c), 1))
    v = gradients(np.array(a, float)[:, None], np.asarray(c, float), n, layers, kind, x, y)
    da[:], dc[:] = x[:, 0], y[:, 0]
    return float(v[0])


# -- the same circuit on a noisy machine ----------------------------------------------------------------------------
# noise = (depolarising per one-qubit rotation, per CZ, amplitude damping per layer, dephasing per layer, readout flip)
@jit
def noisy_probabilities(a, n, layers, kind, noise, out):
    """Outcome distribution from the density matrix."""
    D = 1 << n
    rho = np.zeros((D, D), np.complex128)
    rho[0, 0] = 1
    p1, p2, gamma, lam, flip = noise
    for l in range(layers + 1):
        for q in range(n):
            y, z = a[2 * n * l + q] / 2, a[2 * n * l + n + q] / 2 if l < layers else 0.0
            lo, hi, h = np.exp(-1j * z), np.exp(1j * z), 1 << q
            u00, u01, u10, u11 = lo * np.cos(y), -lo * np.sin(y), hi * np.sin(y), hi * np.cos(y)
            for r in range(D):
                if r & h:
                    continue
                for c in range(D):
                    if c & h:
                        continue
                    w, x, s, t = rho[r, c], rho[r, c | h], rho[r | h, c], rho[r | h, c | h]
                    w, x, s, t = (u00 * w + u01 * s, u00 * x + u01 * t, u10 * w + u11 * s, u10 * x + u11 * t)
                    e, f = w * np.conj(u00) + x * np.conj(u01), w * np.conj(u10) + x * np.conj(u11)
                    g, k = s * np.conj(u00) + t * np.conj(u01), s * np.conj(u10) + t * np.conj(u11)
                    m = p1 * (e + k) / 2
                    rho[r, c], rho[r | h, c | h] = (1 - p1) * e + m, (1 - p1) * k + m
                    rho[r, c | h], rho[r | h, c] = (1 - p1) * f, (1 - p1) * g
        if l == layers:
            break
        if kind == 0:
            for q in range(n - 1):
                b0, b1 = 1 << q, 2 << q
                both = b0 | b1
                for r in range(D):
                    for c in range(D):
                        if (r & both == both) != (c & both == both):
                            rho[r, c] = -rho[r, c]
                for r in range(D):
                    if r & both:
                        continue
                    for c in range(D):
                        if c & both:
                            continue
                        tr = rho[r, c] + rho[r | b0, c | b0] + rho[r | b1, c | b1] + rho[r | both, c | both]
                        for x in (0, b0, b1, both):
                            for y in (0, b0, b1, both):
                                rho[r | x, c | y] = (1 - p2) * rho[r | x, c | y] + (p2 * tr / 4 if x == y else 0)
        for q in range(n):
            h, off = 1 << q, np.sqrt(1 - gamma) * (1 - lam)
            for r in range(D):
                if r & h:
                    continue
                for c in range(D):
                    if c & h:
                        continue
                    rho[r, c] += gamma * rho[r | h, c | h]
                    rho[r | h, c | h] *= 1 - gamma
                    rho[r, c | h] *= off
                    rho[r | h, c] *= off
    for i in range(D):
        out[i] = rho[i, i].real
    for q in range(n):
        for i in range(D):
            if not i >> q & 1:
                x, y = out[i], out[i | 1 << q]
                out[i], out[i | 1 << q] = (1 - flip) * x + flip * y, (1 - flip) * y + flip * x


@jit
def pauli(re, im, q, which):
    """Apply X (1), Y (2) or Z (3) to qubit q, up to a phase."""
    h = 1 << q
    for i in range(len(re)):
        if i & h:
            continue
        j = i | h
        if which != 3:
            re[i], re[j], im[i], im[j] = re[j], re[i], im[j], im[i]
        if which != 1:
            re[j], im[j] = -re[j], -im[j]


@jit
def draw(re, im, r):
    """Measure all qubits of a state vector."""
    u = rand(r)
    for i in range(len(re)):
        u -= re[i] ** 2 + im[i] ** 2
        if u < 0:
            return i
    return len(re) - 1


@jit
def fault(re, im, q, n, which):
    """A two-qubit Pauli after CZ(q, q + 1), carried past the CZ gates of the same layer that come later in the density-matrix
    code: an X or Y on q + 1 picks up a Z on q + 2."""
    a, b = which & 3, which >> 2
    if a:
        pauli(re, im, q, a)
    if b:
        pauli(re, im, q + 1, b)
        if b != 3 and q + 2 < n:
            pauli(re, im, q + 2, 3)


@jit
def noisy_shots(a, n, layers, kind, noise, r, out):
    """The same noise, one shot at a time: most shots meet no fault and share one simulation, the others get their own
    random Pauli faults. Ten to thirty times faster than the density matrix. Idling is Pauli-twirled, as on the device."""
    p1, p2, gamma, lam, flip = noise
    D, links = 1 << n, n - 1 if kind == 0 else 0
    block = 2 * n + links                                   # places for faults per layer: rotations, CZ, idling
    P = np.empty(block * layers + n)
    z = (1 - np.sqrt(1 - gamma) * (1 - lam)) / 2 - gamma / 4
    for i in range(len(P)):
        k = i % block
        P[i] = 0.75 * p1 if k < n else 15 / 16 * p2 if k < n + links else gamma / 2 + z
    clean = np.prod(1 - P)
    re, im, x, y = np.empty((D, 1)), np.empty((D, 1)), np.empty(D), np.empty(D)
    run(a.reshape(-1, 1), n, layers, kind, re, im)
    cum, hit = np.cumsum(re ** 2 + im ** 2), np.empty(len(P), np.bool_)
    for t in range(len(out)):
        u = rand(r)
        if u < clean:
            out[t] = min(np.searchsorted(cum, rand(r) * cum[-1], side="right"), D - 1)
        else:
            left, alive, found = 1 - u, 1.0, False          # which place failed first; later ones fail independently
            for i in range(len(P)):
                if found:
                    hit[i] = rand(r) < P[i]
                else:
                    left -= alive * P[i]
                    alive *= 1 - P[i]
                    hit[i] = found = left < 0 or i == len(P) - 1
            x[:] = 0
            y[:] = 0
            x[0] = 1
            for l in range(layers + 1):
                b = l * block
                for q in range(n):
                    ry(x, y, q, a[2 * n * l + q])
                    if l < layers:
                        rz(x, y, q, a[2 * n * l + n + q])
                    if hit[b + q]:
                        pauli(x, y, q, 1 + int(rand(r) * 3))
                if l == layers:
                    break
                if kind == 0:
                    cz_line(x, y)
                    for q in range(links):                  # CZ gates commute, so a fault may wait; see fault()
                        if hit[b + n + q]:
                            fault(x, y, q, n, 1 + int(rand(r) * 15))
                for q in range(n):
                    if hit[b + n + links + q]:
                        w = rand(r) * (gamma / 2 + z)
                        pauli(x, y, q, 1 if w < gamma / 4 else 2 if w < gamma / 2 else 3)
            out[t] = draw(x, y, r)
        for q in range(n):
            if rand(r) < flip:
                out[t] ^= 1 << q


@jit
def measure(a, c, n, layers, kind, shots, mode, noise, r):
    """Value of one circuit as a device reports it, from `shots` bitstrings. mode: see evaluate()."""
    D, v = 1 << n, 0.0
    got = np.empty(max(shots, 1), np.int64)
    if mode == 1 and shots:
        noisy_shots(a, n, layers, kind, noise, r, got)
    else:
        p = np.empty(D)
        if mode == 2:
            p[:] = 1 / D
        elif mode == 1:
            noisy_probabilities(a, n, layers, kind, noise, p)
        else:
            re, im = np.empty((D, 1)), np.empty((D, 1))
            run(a.reshape(-1, 1), n, layers, kind, re, im)
            for i in range(D):
                p[i] = re[i, 0] ** 2 + im[i, 0] ** 2
        if shots == 0:
            for i in range(D):
                v += p[i] * c[i]
            return v
        p = np.cumsum(p)
        for t in range(shots):
            got[t] = min(np.searchsorted(p, rand(r) * p[-1], side="right"), D - 1)
    for i in got:
        v += c[i]
    return v / shots


@pjit
def sample_circuits(angles, n, layers, kind, noise, rng, out):
    """Measured bitstrings (as integers) for many circuits: out[row, shot]."""
    for i in prange(len(angles)):
        noisy_shots(angles[i], n, layers, kind, noise, rng[i], out[i])


@jit
def evaluate(boards, W, c, n, layers, kind, shots, mode, noise, r):
    """Values of many boards [batch, 36] for their sides to move, averaged over the ensemble. shots 0: exact expectation.
    mode 0: ideal, 1: noisy, 2: coin flips in place of a device, 3: ideal, but every angle rounded to a multiple of noise[0]
    (with pi/2 only Clifford gates are left)."""
    M, B, A = len(W), len(boards), W.shape[2]
    a, rows = np.zeros((A, M * B)), np.empty(32, np.int64)
    for b in range(B):
        m = features(boards[b], rows)
        for e in range(M):
            if kind < -1:                           # the bits after the stream, written as one angle per qubit
                z = np.empty(n)
                remember(W[e], rows, m, n, layers, kind, z)
                a[:n, e * B + b] = np.arccos(np.minimum(1.0, np.maximum(-1.0, z)))
                continue
            for i in range(m):
                w = W[e, rows[i]]
                for k in range(A):
                    a[k, e * B + b] += w[k]
    if mode == 3:
        a = np.round(a / noise[0]) * noise[0]
    out = np.zeros(B)
    if kind >= 2 or (shots == 0 and mode in (0, 3)):
        scores = np.empty((c.shape[1], M * B))
        for e in range(M):
            for i in range(c.shape[1]):
                scores[i, e * B:(e + 1) * B] = c[e, i]
        v = exact_values(a, scores, n, layers, max(kind, -1))
    else:
        v = np.empty(M * B)
        for x in range(M * B):
            v[x] = measure(a[:, x].copy(), c[x // B], n, layers, kind, shots, mode, noise, r)
    for x in range(M * B):
        out[x % B] += v[x] / M
    return out


# -- players --------------------------------------------------------------------------------------------------------
@jit
def material(s):
    v = 0.0
    for i in range(25):
        v += -WORTH[s[i] - 10] if s[i] > 10 else WORTH[s[i]]
    for i in range(5):
        v += IN_HAND[i] * (s[25 + i] - s[30 + i])
    return v


@jit
def search(s, depth, lo, hi):
    """Plain alpha-beta on material: the classical sparring partner. A loop, because Numba cannot cache recursion."""
    S, M = np.empty((depth + 1, 36), np.int8), np.empty((depth + 1, 256, 3), np.int64)
    n, i, a, b = np.full(depth + 1, -1), np.zeros(depth + 1, np.int64), np.empty(depth + 1), np.empty(depth + 1)
    S[0], a[0], b[0], d = s, lo, hi, 0
    while True:
        if d == depth:
            v = material(S[d])
        else:
            if n[d] < 0:                                # a new node
                n[d], i[d] = legal(S[d], M[d]), 0
            if n[d] == 0:
                v = d - depth - 1000.0
            elif i[d] == n[d] or a[d] >= b[d]:
                v = a[d]
            else:                                       # one move deeper
                m = M[d, i[d]]
                i[d] += 1
                S[d + 1], a[d + 1], b[d + 1], n[d + 1] = step(S[d], m[0], m[1], m[2]), -b[d], -a[d], -1
                d += 1
                continue
        if d == 0:
            return v
        d -= 1
        a[d] = max(a[d], -v)


@jit
def pick(s, keys, checks, ply, out, n, who, W, c, qubits, layers, kind, shots, mode, noise, r):
    """Best move one ply ahead and its value. who 0: random; 1, 2, ..: material search of that depth; 100: the circuit;
    200: the circuit looking at every reply as well."""
    if who == 0:
        return int(rand(r) * n), 0.0
    value, boards, asked = np.empty(n), np.empty((n, 36), np.int8), np.empty(n, np.int64)
    m = 0
    for i in range(n):
        q = step(s, out[i, 0], out[i, 1], out[i, 2])
        end = repetition(keys, checks, ply, q)
        if end != 2:
            value[i] = -end * (1000.0 if who < 100 else 1.0)
        elif who < 100:
            value[i] = -search(q, who - 1, -1e9, 1e9)
        elif not can_answer(q):
            value[i] = 1.0
        elif who == 100:
            boards[m], asked[m] = q, i
            m += 1
        else:
            reply = np.empty((256, 3), np.int64)
            k = legal(q, reply)
            after = np.empty((k, 36), np.int8)
            for j in range(k):
                after[j] = step(q, reply[j, 0], reply[j, 1], reply[j, 2])
            value[i] = evaluate(after, W, c, qubits, layers, kind, shots, mode, noise, r).min()
    if m:
        value[asked[:m]] = -evaluate(boards[:m], W, c, qubits, layers, kind, shots, mode, noise, r)
    best, choice, ties = -1e9, 0, 0
    for i in range(n):
        if value[i] > best:
            best, choice, ties = value[i], i, 1
        elif value[i] == best:
            ties += 1
            if rand(r) * ties < 1:
                choice = i
    return choice, best


@pjit
def _matches(games, opening, max_ply, rng, open_rng, whoA, A, whoB, B, score, plies):
    for g in prange(games):
        r, o = rng[g], open_rng[g // 2].copy()          # both colours get the same opening
        keys, checks, out = np.empty(max_ply + 8, np.uint64), np.zeros(max_ply + 8, np.bool_), np.empty((256, 3), np.int64)
        while True:                                     # a random opening after which nothing hangs
            s, ply, ok = START.copy(), 0, True
            keys[0] = key(s)
            for _ in range(opening):
                n = legal(s, out)
                if n == 0:
                    ok = False
                    break
                i = int(rand(o) * n)
                s = step(s, out[i, 0], out[i, 1], out[i, 2])
                ply += 1
                keys[ply], checks[ply] = key(s), in_check(s)
            if ok and legal(s, out) and abs(search(s, 2, -1e9, 1e9)) < 3:
                break
        result = 0
        while ply < max_ply:
            n = legal(s, out)
            if n == 0:
                result = -1 if s[35] == 0 else 1
                break
            if (s[35] == 0) == (g % 2 == 0):
                i, _ = pick(s, keys, checks, ply, out, n, whoA, *A, r)
            else:
                i, _ = pick(s, keys, checks, ply, out, n, whoB, *B, r)
            q = step(s, out[i, 0], out[i, 1], out[i, 2])
            end = repetition(keys, checks, ply, q)
            s, ply = q, ply + 1
            keys[ply], checks[ply] = key(s), in_check(s)
            if end != 2:
                result = end if s[35] == 0 else -end
                break
        score[g] = 0.5 + 0.5 * (result if g % 2 == 0 else -result)
        plies[g] = ply


IDEAL = np.zeros(5)


def player(net: Net | None = None, *, kind=None, shots=0, mode=0, noise=IDEAL):
    """Arguments of `pick` that describe a circuit player."""
    if net is None:
        return (np.zeros((1, 1, 1), np.float32), np.zeros((1, 1), np.float32), 1, 0, 3, 0, 0, IDEAL)
    kind = (0 if net.entangle else 1) if kind is None else kind
    return (net.W.astype(np.float32), net.c.astype(np.float32), net.n, net.layers, kind, shots, mode, np.asarray(noise, float))


def matches(a, b, games=200, *, seed=0, opening=4, max_ply=150):
    """Scores of `a` (1, 1/2, 0) and game lengths. a, b: (who, player(...))."""
    score, plies = np.empty(games), np.empty(games, np.int64)
    _matches(games, opening, max_ply, seeds(seed, games), seeds(seed + 10 ** 6, games // 2 + 1), a[0], a[1], b[0], b[1], score, plies)
    return score, plies


# -- learning -------------------------------------------------------------------------------------------------------
@pjit
def _collect(S, plies, keys, checks, rng, steps, eps, max_ply, targets, W, c, n, layers, kind, shots, mode, noise, rows, y):
    for g in prange(len(S)):
        r, out = rng[g], np.empty((256, 3), np.int64)
        tmp = np.empty(32, np.int64)
        for t in range(steps):
            s = S[g].copy()
            m = legal(s, out)
            i, best = pick(s, keys[g], checks[g], plies[g], out, m, 100, W, c, n, layers, kind, shots, mode, noise, r)
            features(s, tmp)
            rows[g, t] = tmp[:ACTIVE]
            y[g, t] = min(best, 1.0) if targets == 0 else (1.0 if rand(r) < 0.5 else -1.0)
            if rand(r) < eps:
                i = int(rand(r) * m)
            q = step(s, out[i, 0], out[i, 1], out[i, 2])
            end = repetition(keys[g], checks[g], plies[g], q)
            plies[g] += 1
            S[g] = q
            keys[g, plies[g]], checks[g, plies[g]] = key(q), in_check(q)
            if end != 2 or plies[g] >= max_ply or not can_answer(q) or legal(q, out) == 0:
                S[g], plies[g] = START, 0
                keys[g, 0], checks[g, 0] = key(START), False


BLOCK = 32


@pjit
def _gradients(rows, y, weight, W, c, n, layers, kind, da, dc, err):
    """Gradient of the weighted squared error, sample by sample."""
    for g in prange((len(y) + BLOCK - 1) // BLOCK):
        lo, hi = g * BLOCK, min(len(y), (g + 1) * BLOCK)
        a = np.zeros((W.shape[1], hi - lo))
        x, z = np.empty(a.shape), np.empty((len(c), hi - lo))
        for i in range(lo, hi):
            for f in rows[i]:
                for k in range(len(a)):
                    a[k, i - lo] += W[f, k]
        v = gradients(a, c, n, layers, kind, x, z)
        for i in range(lo, hi):
            err[i] = v[i - lo] - y[i]
            f = 2 * err[i] * weight[i] / len(y)
            for k in range(len(a)):
                da[i, k] = f * x[k, i - lo]
            for k in range(len(c)):
                dc[i, k] = f * z[k, i - lo]


@pjit
def _stream_gradients(rows, y, weight, W, c, n, layers, kind, da, dc, err):
    """The same for the models that remember in bits; da: [batch, pieces, angles]."""
    for i in prange(len(y)):
        err[i] = remember_gradients(W, rows[i], c, n, layers, kind, da[i], dc[i]) - y[i]
        f = 2 * err[i] * weight[i] / len(y)
        da[i] *= f
        dc[i] *= f


@pjit
def _adam(w, g, m, v, lr, t):
    c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
    for i in prange(len(w)):
        for k in range(w.shape[1]):
            m[i, k] = 0.9 * m[i, k] + 0.1 * g[i, k]
            v[i, k] = 0.999 * v[i, k] + 0.001 * g[i, k] ** 2
            w[i, k] -= lr * (m[i, k] / c1) / (np.sqrt(v[i, k] / c2) + 1e-6)


@jit
def _scatter(G, rows, da):
    G[:] = 0
    for i in range(len(rows)):
        for f in rows[i]:
            for k in range(G.shape[1]):
                G[f, k] += da[i, k]


class Learner:
    """An ensemble of circuits that teaches itself from one stream of games.

    The members play as one player, by averaging their values. Each new position is shown to every member a random
    number of times, Poisson(1): online bagging (Oza and Russell, 2001), so the members see different data although
    only one stream is played. Everything random comes from `seed`.
    """

    def __init__(self, seed=0, n=6, layers=3, kind=0, members=1, games=128, buffer=400_000, max_ply=120, spread=0.05, mask=None):
        rng = self.rng = np.random.default_rng(seed)
        self.n, self.layers, self.kind, self.max_ply = n, layers, kind, max_ply
        A = n * (2 * layers + 1)
        self.W = rng.uniform(-spread, spread, (members, FEATURES, A)).astype(np.float32)
        self.W[:, -1] *= 10                                     # the constant row: where the circuit rests
        self.mask = mask                                        # optional [FEATURES, A] of 0 and 1: which angles a row may turn
        if mask is not None:
            self.W *= mask
        width, size = (2 ** n, 1) if kind < 2 else (A + 1, 0.1)
        self.raw = rng.uniform(-size, size, (members, 1, width)).astype(np.float32)
        self.moments = [np.zeros_like(x) for x in (self.W, self.W, self.raw, self.raw)]
        self.S, self.plies = np.tile(START, (games, 1)), np.zeros(games, np.int64)
        self.keys, self.checks = np.zeros((games, max_ply + 2), np.uint64), np.zeros((games, max_ply + 2), bool)
        self.keys[:, 0] = key(START)
        self.streams = seeds(seed + 1, games)
        self.rows, self.y = np.zeros((buffer, ACTIVE), np.int64), np.zeros(buffer)
        self.copies = np.zeros((members, buffer))
        self.seen = self.updates = 0

    @property
    def scores(self):
        return (np.tanh(self.raw) if self.kind < 2 else self.raw)[:, 0]

    def net(self) -> Net:
        return Net(self.W.copy(), self.scores.copy(), self.n, self.layers, self.kind == 0)

    def collect(self, steps=100, eps=0.15, *, shots=0, mode=0, noise=IDEAL, targets=0):
        """Play `steps` moves in every game and append the positions to the stream. targets=1: labels are coin flips."""
        games = len(self.S)
        rows, y = np.empty((games, steps, ACTIVE), np.int64), np.empty((games, steps))
        _collect(self.S, self.plies, self.keys, self.checks, self.streams, steps, eps, self.max_ply, targets, self.W,
                 self.scores, self.n, self.layers, self.kind, shots, mode, np.asarray(noise, float), rows, y)
        at = (self.seen + np.arange(games * steps)) % len(self.y)
        self.rows[at], self.y[at] = rows.reshape(-1, ACTIVE), y.ravel()
        self.copies[:, at] = self.rng.poisson(1, (len(self.W), len(at))) if len(self.W) > 1 else 1
        self.seen += games * steps

    def fit(self, updates=400, batch=256, lr=2e-3) -> float:
        """Adam on the squared distance to the targets. Returns the mean loss."""
        A = self.W.shape[2]
        stream = self.kind < -1
        da, dc, err = np.empty((batch, ACTIVE, A) if stream else (batch, A)), np.empty((batch, self.raw.shape[2])), np.empty(batch)
        G, loss = np.empty((FEATURES, A)), 0.0
        for _ in range(updates):
            self.updates += 1
            for e in range(len(self.W)):
                i = self.rng.integers(0, min(self.seen, len(self.y)), batch)
                c = self.scores[e].astype(float)
                (_stream_gradients if stream else _gradients)(self.rows[i], self.y[i], self.copies[e, i], self.W[e], c, self.n, self.layers, self.kind, da, dc, err)
                _scatter(G, self.rows[i].reshape(-1, 1) if stream else self.rows[i], da.reshape(-1, A))
                if self.mask is not None:
                    G *= self.mask
                g = dc.sum(0, keepdims=True) * (1 - c ** 2 if self.kind < 2 else 1)
                m, v, mr, vr = (x[e] for x in self.moments)
                _adam(self.W[e], G, m, v, lr, self.updates)
                _adam(self.raw[e], g, mr, vr, lr * (3 if self.kind < 2 else 1), self.updates)
                loss += float(np.mean(err ** 2)) / len(self.W)
        return loss / updates


def rate(progress: float, lr: float = 2e-3) -> float:
    """Learning-rate schedule: full, then 0.3, then 0.1."""
    return lr * (1 if progress < 0.6 else 0.3 if progress < 0.85 else 0.1)
