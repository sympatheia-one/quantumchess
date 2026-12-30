"""Machine-check every claim of the paper that has a proof. Writes results/claims.json.

    python scripts/verify_claims.py [--positions 1500]

A claim fails loudly: the script exits non-zero if any check does not hold.
"""
import argparse
import itertools
import json
import random
import sys

import chess
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector

from quantumchess.devices import calibration
from quantumchess.kernels import AmplitudeKernel, DuelKernel, Slate
from quantumchess.rules_oracle import amplified_legal_search, rules_oracle

CLAIMS = {}


def claim(fn):
    CLAIMS[fn.__name__] = fn
    return fn


def dist(qc):
    qc = qc.remove_final_measurements(inplace=False)
    n = qc.num_qubits
    return Statevector(qc).probabilities(), ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


@claim
def oracle_correct_and_clean(a):
    """Theorem 1: on every tested position all 4096 answers match the rules; work qubits return to 0."""
    oracle, rng = rules_oracle(), random.Random(2026)
    starts = [chess.STARTING_FEN, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
              "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
              "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"]
    seen, mismatches = dict(positions=0, check=0, en_passant=0, castling=0, promotion=0), 0
    while seen["positions"] < a.positions:
        board = chess.Board(rng.choice(starts))
        for _ in range(60):
            if board.is_game_over():
                break
            moves = list(board.legal_moves)
            want = {(m.from_square, m.to_square) for m in moves}
            got = {(int(f), int(t)) for f, t in zip(*np.nonzero(oracle.truth_table(board)))}
            mismatches += got != want
            seen["positions"] += 1
            seen["check"] += board.is_check()
            seen["en_passant"] += board.has_legal_en_passant()
            seen["castling"] += any(board.is_castling(m) for m in moves)
            seen["promotion"] += any(m.promotion for m in moves)
            board.push(rng.choice(moves))
    gates = oracle.gates
    return mismatches == 0 and gates == gates[::-1], {**seen, "answers_checked": seen["positions"] * 4096,
                                                      "mismatches": mismatches, "palindrome": gates == gates[::-1]}


@claim
def amplified_rule_search(a):
    """Corollary 1: Grover over all from/to pairs follows sin^2((2k+1)theta)."""
    _, h = amplified_legal_search(chess.Board())
    th = np.arcsin(np.sqrt(20 / 4096))
    err = max(abs(x - np.sin((2 * k + 1) * th) ** 2) for k, x in enumerate(h))
    return err < 1e-9 and h[-1] > 0.99, {"oracle_calls": len(h) - 1, "p_legal": h[-1], "p_uniform": h[0],
                                         "classical_expected_probes": 4097 / 21, "max_deviation": err}


@claim
def policy_exact_and_no_illegal(a):
    """Theorem 2: accepted samples follow p_m / sum p for every k; illegal moves have probability 0."""
    worst_tv, worst_illegal, n_cases = 0.0, 0.0, 0
    rng = np.random.default_rng(0)
    for n, k, _ in itertools.product((2, 3, 4), (0, 1, 2), range(5)):
        logits = rng.normal(size=2 ** n) * 3
        logits[rng.random(2 ** n) < 0.5] = -np.inf
        logits[rng.integers(2 ** n)] = 0
        s, kernel = Slate(list(range(2 ** n)), logits), AmplitudeKernel(n=n, iterations=k)
        (_, qc, params), = kernel.jobs([s])
        probs, bits = dist(qc.assign_parameters(params))
        got = np.zeros(2 ** n)
        idx, flag = bits[:, :n] @ (1 << np.arange(n)), bits[:, n] == 1
        np.add.at(got, idx[flag], probs[flag])
        p = kernel.probabilities(s)
        worst_illegal = max(worst_illegal, got[p == 0].sum())
        worst_tv = max(worst_tv, abs(got / got.sum() - p / p.sum()).sum() / 2)
        n_cases += 1
    return worst_tv < 1e-9 and worst_illegal < 1e-12, {"cases": n_cases, "max_tv_distance": worst_tv,
                                                       "max_illegal_probability": worst_illegal}


@claim
def data_is_delocalised(a):
    """Lemma 6: changing one stored move by d shifts all N rotation angles by exactly |d|/N, and
    sum(alpha^2) = sum(theta^2)/N."""
    from quantumchess.kernels import _gray_transform
    rng, worst = np.random.default_rng(3), 0.0
    for n in (2, 3, 4, 5):
        N, M = 2 ** n, _gray_transform(n)
        th = rng.uniform(0, np.pi, N)
        for m in range(N):
            d = np.zeros(N)
            d[m] = -th[m]                         # the move becomes illegal
            worst = max(worst, np.abs(np.abs(M @ (th + d) - M @ th) - th[m] / N).max())
        worst = max(worst, abs(((M @ th) ** 2).sum() - (th ** 2).sum() / N))
    return worst < 1e-12, {"max_deviation": worst}


@claim
def no_coherence_no_amplification(a):
    """Proposition 3: with phases erased after each oracle call, P(good) stays at M/N for every k."""
    worst = 0.0
    for n, M in ((2, 1), (3, 1), (4, 1), (6, 2), (6, 7)):
        N = 2 ** n
        psi = np.zeros(2 * N)
        psi[N:N + M] = N ** -0.5          # good moves carry flag 1
        psi[M:N] = N ** -0.5              # the rest carry flag 0
        reflect, rho = 2 * np.outer(psi, psi) - np.eye(2 * N), np.outer(psi, psi)
        for _ in range(20):
            rho = np.diag(np.diag(rho))   # the oracle's phase leaves no trace on a diagonal state
            rho = reflect @ rho @ reflect
            worst = max(worst, abs(np.diag(rho)[N:].sum() - M / N))
    return worst < 1e-12, {"max_deviation_from_M_over_N": worst, "iterations_tested": 20}


def _faults(kernel, target, circuit=None):
    """Every single Pauli fault after every gate, and every readout flip, with its consequence.

    Yields (gate name, label, number of qubits, Pauli string, P(accepted and wrong)).
    """
    logits = np.zeros(4)
    logits[target] = 1
    slate = Slate("abcd", logits)
    qc = circuit or kernel.circuit(target)
    where = {qc.find_bit(i.clbits[0]).index: qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "measure"}
    steps = [(i.operation, [qc.find_bit(q).index for q in i.qubits]) for i in qc.data
             if i.operation.name not in ("measure", "barrier")]
    n = qc.num_qubits
    basis = ((np.arange(2 ** n)[:, None] >> [where[c] for c in range(len(where))]) & 1).astype(np.uint8)

    def wrong(probs, bits):
        return float(sum(p for p, b in zip(probs, bits) if p > 1e-12 and any(j != target for j in kernel.decode(b[None], slate))))

    def is_idle(op):
        return (op.label or "").startswith("idle")

    out = []
    for i, (op, qs) in enumerate(steps):
        for ps in itertools.product("IXYZ", repeat=len(qs)):
            if set(ps) == {"I"}:
                continue
            state = QuantumCircuit(n)
            for j, (o, q) in enumerate(steps):
                if not is_idle(o):
                    state.append(o, q)
                if j == i:
                    for q1, p in zip(qs, ps):
                        state.append(Pauli(p), [q1])
            out.append((op.name, op.label, len(qs), "".join(ps), wrong(Statevector(state).probabilities(), basis)))
    state = QuantumCircuit(n)
    for o, q in steps:
        if not is_idle(o):
            state.append(o, q)
    probs = Statevector(state).probabilities()
    for c in range(len(where)):
        flipped = basis.copy()
        flipped[:, c] ^= 1
        out.append(("readout", None, 1, "X", wrong(probs, flipped)))
    return out


def _tree(rng, spread):
    """A random policy over 4 moves, opponent policy over 4 replies and values in (0, 1], as one 16-slot slate."""
    pi, q = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4), size=4)
    v = np.exp(-spread * rng.random((4, 4)))
    p = pi[:, None] * q * v
    return pi, (q * v).sum(1), Slate(list(range(16)), np.log(p.ravel()))


@claim
def lookahead_improves_policy(a):
    """Lookahead theorem: with slots policy*reply*value, accepted moves follow pi*W/E[W] for every k, and the
    expected value rises by exactly Var(W)/E(W); t rounds concentrate on the best move at the stated rate."""
    rng, worst, least = np.random.default_rng(5), 0.0, 1.0
    for k, _ in itertools.product((0, 1, 2), range(10)):
        pi, W, s = _tree(rng, 2.0)
        (_, qc, params), = AmplitudeKernel(n=4, iterations=k).jobs([s])
        probs, bits = dist(qc.assign_parameters(params))
        flag = bits[:, 4] == 1
        got = np.bincount((bits[flag][:, :4] @ (1 << np.arange(4))) // 4, probs[flag], 4)
        got /= got.sum()
        mean, var = pi @ W, pi @ W ** 2 - (pi @ W) ** 2
        worst = max(worst, abs(got - pi * W / mean).max(), abs(got @ W - mean - var / mean))
        least = min(least, got @ W - mean)
        best, rho = W.argmax(), np.sort(W)[-2] / W.max()
        for t in (1, 5, 20):
            pt = pi * W ** t / (pi @ W ** t)
            worst = max(worst, 1 - (1 / pi[best] - 1) * rho ** t - pt[best])
    return worst < 1e-9 and least > 0, {"cases": 30, "max_deviation": worst, "smallest_improvement": least}


@claim
def improvement_survives_noise(a):
    """Lookahead theorem, noisy part: E_noisy[W] >= w E'[W] with w = FS/(FS+1-F), so the policy still improves
    whenever Var(W)/E(W)^2 > (1-F)/(FS)."""
    from quantumchess.devices import open_device
    rows, ok = [], True
    for lam, spread, k in itertools.product((0.3, 1, 3, 10), (2.0, 8.0), (0, 1)):
        rng, dev, kernel = np.random.default_rng(6), open_device(f"noisy:{lam}", seed=6), AmplitudeKernel(n=4, iterations=k)
        margin, promised, improved, promised_ok = 1.0, 0, 0, 0
        for _ in range(12):
            pi, W, s = _tree(rng, spread)
            job, = kernel.jobs([s])
            got = kernel.decode(dev.run([job], 4000)[0][0], s) // 4
            F, S = dev.cost(*job[:2]).est_fidelity, kernel.flag_probability(s, k)
            mean, second = pi @ W, pi @ W ** 2
            se = W[got].std() / len(got) ** .5
            margin = min(margin, W[got].mean() - F * S / (F * S + 1 - F) * second / mean + 3 * se)
            up, sure = W[got].mean() > mean - 3 * se, (second / mean ** 2 - 1) > (1 - F) / (F * S)
            improved, promised, promised_ok = improved + bool(W[got].mean() > mean), promised + bool(sure), promised_ok + bool(sure and up)
        rows.append({"noise": lam, "spread": spread, "k": k, "improved_of_12": improved, "promised": promised, "margin": margin})
        ok &= margin >= 0 and promised_ok == promised
    return ok, {"rows": rows}


@claim
def code_detects_single_faults(a):
    """Theorem 5: every single-qubit Pauli fault and every readout flip is harmless or detected;
    only two-qubit faults of the three encoding gates can slip through."""
    kernel = DuelKernel(True)
    faults = [f for t in range(4) for f in _faults(kernel, t)]
    single = [f[-1] for f in faults if f[0] != "cx"]
    harmful = sum(f[-1] > 1e-9 for f in faults if f[0] == "cx") / 4
    return max(single) < 1e-12, {"single_faults_checked": len(single), "max_undetected": max(single),
                                 "harmful_two_qubit_faults_of_45": harmful}


@claim
def first_order_prediction(a):
    """Eq. (9): error per accepted sample predicted from calibration data alone, no fitted
    parameter: sum over single faults of the compiled circuit, compared with the noisy simulation."""
    from quantumchess.devices import open_device
    with open("results/kernels.json") as fh:
        sim = json.load(fh)["data"]
    cal, rows, ok = calibration("FakePittsburgh"), [], True
    dev = open_device("noisy:1")
    for name, kernel in (("duel", DuelKernel()), ("duel422", DuelKernel(True))):
        faults = [_faults(kernel, t, dev.compiled((name, t), kernel.circuit(t))) for t in range(4)]
        for lam in (0.3, 1.0):
            total = 0.0
            for op, label, k, pauli, bad in itertools.chain(*faults):
                if op == "readout":
                    rate = cal["readout"]
                elif op == "cz":
                    rate = 4 / 3 * cal["cz"] / 16
                elif op in ("sx", "x"):
                    rate = 2 * cal["sx"] / 4
                elif label:                                   # Pauli twirl of thermal relaxation
                    t = float(label.split()[1])
                    flip = (1 - np.exp(-t / cal["t1"])) / 4
                    rate = flip if pauli in "XY" else (1 - np.exp(-t / cal["t2"])) / 2 - flip
                else:
                    rate = 0.0                                # rz is virtual
                total += lam * rate * bad / 4
            got = [r for r in sim if r["kernel"] == name and r["noise"] == lam]
            err = float(np.mean([r["error"] for r in got]))
            se = float(np.sqrt(sum(r["error_se"] ** 2 for r in got)) / len(got))
            rows.append({"kernel": name, "noise": lam, "predicted": total, "simulated": err, "se": se})
            # first order is exact as noise -> 0; allow the O(noise^2) remainder and 3 sigma
            ok &= abs(total - err) < 3 * se + 0.35 * lam * err
    return ok, {"rows": rows}


@claim
def illegal_bound(a):
    """Theorem 4: P(illegal | accepted) <= (1-F) / (F S + 1 - F) for stochastic noise."""
    from quantumchess.devices import open_device
    rows, ok = [], True
    rng = np.random.default_rng(5)
    for lam in (0.3, 1, 3, 10):
        dev = open_device(f"noisy:{lam}", seed=1)
        for n, k in ((3, 0), (3, 1), (4, 0)):
            kernel = AmplitudeKernel(n=n, iterations=k)
            bad = acc = 0
            bound = 0.0
            for _ in range(6):
                logits = rng.normal(size=2 ** n) * 3
                logits[rng.permutation(2 ** n)[: 2 ** (n - 1)]] = -np.inf
                s = Slate(list(range(2 ** n)), logits)
                job, = kernel.jobs([s])
                got = kernel.decode(dev.run([job], 3000)[0][0], s)
                bad, acc = bad + int(np.isinf(logits[got]).sum()), acc + len(got)
                F, S = dev.cost(*job[:2]).est_fidelity, kernel.flag_probability(s, k)
                bound += (1 - F) / (F * S + 1 - F) / 6
            rows.append({"noise": lam, "n": n, "k": k, "measured": bad / acc, "bound": bound})
            ok &= bad / acc <= bound
    return ok, {"rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=1500)
    args = ap.parse_args()
    out, failed = {}, []
    for name, fn in CLAIMS.items():
        ok, detail = fn(args)
        out[name] = {"claim": " ".join(fn.__doc__.split()), "holds": bool(ok), **detail}
        print("PASS" if ok else "FAIL", name, {k: v for k, v in detail.items() if k != "rows"}, flush=True)
        for r in detail.get("rows", []):
            print("    ", {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
        failed += [] if ok else [name]
    with open("results/claims.json", "w") as fh:
        json.dump(out, fh, indent=1)
    sys.exit(bool(failed))
