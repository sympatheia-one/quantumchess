// Minishogi rules and the board circuit, as in src/quantumshogi/rules.py and net.py. Checked against them by scripts/shogi_page.py.
// A position is {b: 25 squares, h: [my hand, their hand], side}. Pieces 1..10 are the mover's, 11..20 the opponent's.
const Shogi = (() => {
  const DIAG = [[1,-1],[1,1],[-1,-1],[-1,1]], ORTH = [[1,0],[0,-1],[0,1],[-1,0]], GOLD = [...ORTH,[1,-1],[1,1]];
  const STEPS = {1:[[1,0]],2:[...DIAG,[1,0]],3:GOLD,4:[],5:[],6:[...DIAG,...ORTH],7:GOLD,8:GOLD,9:ORTH,10:DIAG};
  const SLIDES = {4:DIAG,9:DIAG,5:ORTH,10:ORTH}, PROMOTE = {1:7,2:8,4:9,5:10}, DEMOTE = {7:1,8:2,9:4,10:5};
  const FEATURES = 2021;
  const start = () => ({b:[6,3,2,4,5,1,...Array(13).fill(0),11,15,14,12,13,16], h:[[0,0,0,0,0],[0,0,0,0,0]], side:0});
  const flip = c => !c ? 0 : c > 10 ? c - 10 : c + 10;

  function attacks(b, s) {
    const c = b[s], mine = c <= 10, k = mine ? c : c - 10, sign = mine ? 1 : -1, r = Math.floor(s / 5), f = s % 5, out = [];
    for (const [dirs, reach] of [[STEPS[k], 1], [SLIDES[k] || [], 4]]) for (const [dr, df] of dirs) for (let n = 1; n <= reach; n++) {
      const rr = r + sign * n * dr, ff = f + sign * n * df;
      if (rr < 0 || rr > 4 || ff < 0 || ff > 4) break;
      out.push(5 * rr + ff);
      if (b[5 * rr + ff]) break;
    }
    return out;
  }
  function attacked(b, byOpponent) {
    const a = new Uint8Array(25);
    b.forEach((c, s) => { if (c && (c > 10) === byOpponent) for (const t of attacks(b, s)) a[t] = 1; });
    return a;
  }
  const inCheck = p => !!attacked(p.b, true)[p.b.indexOf(6)];

  function push(p, m) {
    const b = p.b.slice(), hand = p.h[0].slice();
    let piece;
    if (m.from >= 25) { hand[m.from - 25]--; piece = m.from - 24; }
    else {
      piece = b[m.from]; b[m.from] = 0;
      if (b[m.to]) { const k = b[m.to] - 10; hand[(DEMOTE[k] || k) - 1]++; }
    }
    b[m.to] = m.promote ? PROMOTE[piece] : piece;
    return {b: b.reverse().map(flip), h: [p.h[1].slice(), hand], side: 1 - p.side};
  }
  function legal(p) {
    const out = [];
    const keep = m => {
      const q = push(p, m);
      if (attacked(q.b, false)[q.b.indexOf(16)]) return;
      if (m.from === 25 && inCheck(q) && !legal(q).length) return;          // no mate by dropping a pawn
      out.push(m);
    };
    p.b.forEach((c, s) => {
      if (!c || c > 10) return;
      for (const t of attacks(p.b, s)) if (!p.b[t] || p.b[t] > 10) {
        if (PROMOTE[c] && (t >= 20 || s >= 20)) keep({from: s, to: t, promote: true});
        if (!(c === 1 && t >= 20)) keep({from: s, to: t, promote: false});
      }
    });
    p.h[0].forEach((n, i) => {
      if (n) for (let t = 0; t < 25; t++) if (!p.b[t]) {
        if (i === 0 && (t >= 20 || [0,1,2,3,4].some(r => p.b[5 * r + t % 5] === 1))) continue;
        keep({from: 25 + i, to: t, promote: false});
      }
    });
    return out;
  }
  const square = (p, s) => { if (p.side) s = 24 - s; return 'abcde'[s % 5] + (Math.floor(s / 5) + 1); };
  const text = (p, m) => m.from >= 25 ? 'PSGBR'[m.from - 25] + '@' + square(p, m.to) : square(p, m.from) + square(p, m.to) + (m.promote ? '+' : '');
  const key = p => p.b.join() + '|' + p.h.join('|') + '|' + p.side;

  // 1 / -1 for the side to move in the last position if it has occurred four times, else 0
  function repetition(line) {
    const last = key(line[line.length - 1]), seen = [];
    for (let i = line.length - 1; i >= 0; i -= 2) if (key(line[i]) === last) seen.push(i);
    if (seen.length < 4) return 0;
    const first = seen[seen.length - 1], n = line.length;
    const always = (from, to) => { for (let i = from; i < to; i += 2) if (!inCheck(line[i])) return false; return true; };
    if (always(first + 2, n)) return 1;
    if (always(first + 1, n - 1)) return -1;
    return line[n - 1].side ? 1 : -1;
  }

  // -- the circuit -----------------------------------------------------------------------------------------------------
  // one entry per piece: {row in the table, square or hand}
  function features(p) {
    const kf = p.b.indexOf(6) % 5, ef = p.b.indexOf(16) % 5, mirror = kf > 2 || (kf === 2 && ef > 2);
    const mine = attacked(p.b, false), theirs = attacked(p.b, true), out = [];
    p.b.forEach((c, s) => {
      if (!c) return;
      const own = c > 10 ? theirs : mine, enemy = c > 10 ? mine : theirs, at = mirror ? s - s % 5 + 4 - s % 5 : s;
      out.push({row: 80 * at + 4 * (c - 1) + 2 * enemy[s] + own[s], square: s});
    });
    for (const side of [0, 1]) p.h[side].forEach((n, i) => { for (let j = 0; j < n; j++) out.push({row: 2000 + 10 * side + 2 * i + j, hand: [side, i]}); });
    out.push({row: FEATURES - 1});
    return out;
  }
  const angles = (net, e, rows) => { const a = new Float64Array(net.A); for (const f of rows) for (let k = 0; k < net.A; k++) a[k] += net.w(e, f.row, k); return a; };

  function probabilities(net, a, cz = true) {
    const {n, L} = net, D = 1 << n, re = new Float64Array(D), im = new Float64Array(D);
    re[0] = 1;
    for (let l = 0; l <= L; l++) {
      for (let q = 0; q < n; q++) {
        const t = a[2 * n * l + q] / 2, c = Math.cos(t), s = Math.sin(t), h = 1 << q;
        for (let i = 0; i < D; i++) if (!(i & h)) {
          const x = re[i], y = re[i | h], u = im[i], v = im[i | h];
          re[i] = c * x - s * y; re[i | h] = s * x + c * y; im[i] = c * u - s * v; im[i | h] = s * u + c * v;
        }
      }
      if (l === L) break;
      for (let i = 0; i < D; i++) {
        let t = 0, z = cz ? i & (i >> 1) : 0, odd = 0;
        for (let q = 0; q < n; q++) t += (i >> q & 1 ? 0.5 : -0.5) * a[2 * n * l + n + q];
        while (z) { odd ^= 1; z &= z - 1; }
        const c = odd ? -Math.cos(t) : Math.cos(t), s = odd ? -Math.sin(t) : Math.sin(t), x = re[i], y = im[i];
        re[i] = c * x - s * y; im[i] = s * x + c * y;
      }
    }
    return re.map((x, i) => x * x + im[i] * im[i]);
  }

  // Density matrix with the noise of selfplay.noisy_probabilities: z = [one-qubit, CZ, damping, dephasing, readout]
  function noisy(net, a, z) {
    const {n, L} = net, D = 1 << n, R = new Float64Array(D * D), I = new Float64Array(D * D), [p1, p2, g, lam, ro] = z;
    R[0] = 1;
    for (let l = 0; l <= L; l++) {
      for (let q = 0; q < n; q++) {
        const y = a[2 * n * l + q], h = 1 << q, c = Math.cos(y), s = Math.sin(y), w = l < L ? a[2 * n * l + n + q] : 0, cw = Math.cos(w), sw = Math.sin(w);
        for (let r = 0; r < D; r++) if (!(r & h)) for (let k = 0; k < D; k++) if (!(k & h)) {
          const i00 = r * D + k, i01 = i00 + h, i10 = i00 + h * D, i11 = i10 + h;
          for (const M of [R, I]) {                                            // RY on both sides, in the Pauli basis of this qubit
            const t = M[i00] + M[i11], zc = M[i00] - M[i11], x = M[i01] + M[i10], o = M[i01] - M[i10];
            const z2 = (c * zc - s * x) * (1 - p1), x2 = (s * zc + c * x) * (1 - p1), o2 = o * (1 - p1);
            M[i00] = (t + z2) / 2; M[i11] = (t - z2) / 2; M[i01] = (x2 + o2) / 2; M[i10] = (x2 - o2) / 2;
          }
          if (w) {
            let x = R[i01], y2 = I[i01]; R[i01] = cw * x + sw * y2; I[i01] = cw * y2 - sw * x;
            x = R[i10]; y2 = I[i10]; R[i10] = cw * x - sw * y2; I[i10] = cw * y2 + sw * x;
          }
        }
      }
      if (l === L) break;
      for (let q = 0; q < n - 1; q++) {
        const b0 = 1 << q, b1 = 2 << q, both = b0 | b1, sub = [0, b0, b1, both];
        for (let r = 0; r < D; r++) if (!(r & both)) for (let k = 0; k < D; k++) if (!(k & both)) for (const M of [R, I]) {
          let t = 0;
          for (const x of sub) t += M[(r | x) * D + (k | x)];
          for (const x of sub) for (const y of sub) {
            const j = (r | x) * D + (k | y), sign = (x === both) !== (y === both) ? -1 : 1;
            M[j] = (1 - p2) * sign * M[j] + (x === y ? p2 * t / 4 : 0);
          }
        }
      }
      const off = Math.sqrt(1 - g) * (1 - lam);
      for (let q = 0; q < n; q++) { const h = 1 << q;
        for (let r = 0; r < D; r++) if (!(r & h)) for (let k = 0; k < D; k++) if (!(k & h)) { const i = r * D + k;
          for (const M of [R, I]) { M[i] += g * M[i + h * D + h]; M[i + h * D + h] *= 1 - g; M[i + h] *= off; M[i + h * D] *= off; } }
      }
    }
    const p = Float64Array.from({length: D}, (_, i) => R[i * D + i]);
    for (let q = 0; q < n; q++) for (let i = 0; i < D; i++) if (!(i >> q & 1)) {
      const j = i | 1 << q, x = p[i], y = p[j]; p[i] = (1 - ro) * x + ro * y; p[j] = (1 - ro) * y + ro * x;
    }
    return p;
  }

  // Measure one board: ensemble mean for the side to move, one standard error, and the counts of each member
  function measure(net, p, {shots = 256, noise = null, coin = false, random = Math.random} = {}) {
    const rows = features(p), D = 1 << net.n;
    let value = 0, variance = 0; const counts = [], fused = [];
    for (let e = 0; e < net.members; e++) {
      const a = angles(net, e, rows), c = net.c[e]; fused.push(a);
      const q = coin ? new Float64Array(D).fill(1 / D) : noise ? noisy(net, a, noise) : probabilities(net, a);
      if (!shots) { value += q.reduce((s, x, i) => s + x * c[i], 0) / net.members; continue; }
      const cum = []; let t = 0; for (const x of q) cum.push(t += x);
      const got = new Array(D).fill(0); let s1 = 0, s2 = 0;
      for (let k = 0; k < shots; k++) { const u = random() * t; let i = 0; while (i < D - 1 && cum[i] <= u) i++; got[i]++; s1 += c[i]; s2 += c[i] * c[i]; }
      counts.push(got); value += s1 / shots / net.members; variance += (s2 / shots - (s1 / shots) ** 2) / shots / net.members ** 2;
    }
    return {value, error: Math.sqrt(Math.max(0, variance)), counts, fused, rows};
  }

  // Weights: {n, L, members, scale[member][angle], c[member][bitstring], w: base64 of int8 [member][row][angle]}
  function load(d) {
    const s = atob(d.w), raw = new Int8Array(s.length), A = d.n * (2 * d.L + 1);
    for (let i = 0; i < s.length; i++) raw[i] = s.charCodeAt(i);
    return {...d, A, w: (e, f, k) => raw[(e * FEATURES + f) * A + k] * d.scale[e][k]};
  }
  return {start, attacks, attacked, inCheck, push, legal, text, square, repetition, features, angles, probabilities, noisy, measure, load, PROMOTE};
})();
if (typeof module !== 'undefined') module.exports = Shogi;
