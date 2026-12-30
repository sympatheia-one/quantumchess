"""Does the QPU do quantum mechanics while it plays and learns? Three rival descriptions of the same circuits are held against the
bitstrings that ibm_kingston returned: the full circuit, the circuit without its CZ gates, and the circuit with every qubit dephased
after every layer, which is a classical random walk.

    python scripts/shogi_quantum.py bits      # offline, from the stored counts: results/shogi_quantum_bits.json
    python scripts/shogi_quantum.py witness --device noisy:1      # or ibm:NAME --confirm: results/shogi_witness_*.json
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from quantumshogi.net import circuit, primed, probabilities, state  # noqa: E402
from shogi_evidence import BITS, MATCH, decisions, measured_every_layer  # noqa: E402
import shogi_relearn as relearn  # noqa: E402

MODELS = {"circuit": probabilities, "no CZ": lambda a, n, layers: probabilities(a, n, layers, False), "dephased": measured_every_layer}
Z = 1 - 2.0 * (np.arange(64)[:, None] >> np.arange(6) & 1)                  # [bitstring, qubit]


def fit(counts, p):
    """Each model may add uniform noise; the best share is fitted once for the whole data set. Returns (share, bits per shot by
    which the model beats uniform bits)."""
    def gain(share):
        return float((counts * np.log2(64 * ((1 - share) * p + share / 64))).sum() / counts.sum())
    grid = np.linspace(.005, .995, 199)
    best = max(grid, key=gain)
    return float(best), gain(best)


def compare(counts, angles, score):
    """counts [circuits, 64], angles [circuits, 42], score [circuits, 64]."""
    seen, out = counts / counts.sum(1, keepdims=True), {}
    ps = {k: f(angles, 6, 3) for k, f in MODELS.items()}
    like = {}
    for k, p in ps.items():
        share, gain = fit(counts, p)
        like[k] = (counts * np.log2(64 * ((1 - share) * p + share / 64))).sum(1)
        out[k] = dict(noise=share, bits_per_shot=gain, correlation=float(np.corrcoef((seen * score).sum(1), (p * score).sum(1))[0, 1]),
                      rms=float(np.sqrt(np.mean(((seen - p) * score).sum(1) ** 2))), distance=float(abs(seen - p).sum(1).mean() / 2))
    rng = np.random.default_rng(0)                                          # what shot noise alone does to a perfect circuit
    fake = np.array([rng.multinomial(int(n), p / p.sum()) for n, p in zip(counts.sum(1), ps["circuit"])])
    out["shot noise alone"] = dict(distance=float(abs(fake / fake.sum(1, keepdims=True) - ps["circuit"]).sum(1).mean() / 2))
    for k in ("no CZ", "dephased"):
        out[k]["loses"] = float((like[k] < like["circuit"]).mean())        # share of circuits that the full circuit explains better
    return out


def games():
    match, net, z = json.loads(MATCH.read_text()), primed(), np.load(BITS)
    ds, first = decisions(match), np.concatenate([[0], np.cumsum(z["rows"])])
    angles, score = [], []
    for t in range(len(z["rows"])):
        a = net.angles([b for d in ds if d["turn"] == t for b, r in zip(d["boards"], d["row"]) if r >= 0])
        angles.append(a.reshape(-1, 42)), score.append(np.repeat(net.c, a.shape[1], 0))
    assert sum(map(len, angles)) == first[-1]
    return compare(z["counts"].astype(float), np.concatenate(angles), np.concatenate(score))


def training():
    """The stencils of the training: each angle turned by +90 and -90 degrees. Dephased qubits do not feel an RZ, so 18 of the 42
    slopes would vanish; without CZ gates no qubit would feel an angle of another one."""
    with np.load(relearn.BITS) as f:
        parts, slope, exact, noise, cross, cross_exact, cross_noise = np.split(f["counts"].astype(float).sum(1), np.cumsum(f["rows"])[:-1]), [], [], [], [], [], []
    rest = ([], [], [])
    with tempfile.TemporaryDirectory() as folder:
        t, play = relearn.trainer(folder, "recorded"), relearn.recording()

        def answer(step, jobs):
            a, n, c = np.asarray(jobs[0][2], float), parts[step], t.net.c[0].astype(float)
            for x, y in zip(rest, (n, a, np.repeat(c[None], len(a), 0))):
                x.append(y)
            lessons = min(8, int(t.brain["seen"]))
            if lessons:
                seen, p = (x[-85 * lessons:].reshape(lessons, 85, 64) for x in (n / n.sum(1, keepdims=True), probabilities(a, 6, 3)))
                assert np.allclose(a[-85 * lessons:].reshape(lessons, 85, 42)[:, 1:43] - a[-85 * lessons:].reshape(lessons, 85, 42)[:, :1], np.eye(42) * np.pi / 2)
                half = lambda x: (x[:, 1:43] - x[:, 43:]) / 2
                var = lambda x, s: x @ s ** 2 - (x @ s) ** 2
                slope.append(half(seen @ c)), exact.append(half(p @ c))
                noise.append(np.sqrt((var(p, c)[:, 1:43] + var(p, c)[:, 43:]) / 4 / 1024))
                cross.append(half(seen @ Z)), cross_exact.append(half(p @ Z))
                cross_noise.append(np.sqrt((var(p, Z)[:, 1:43] + var(p, Z)[:, 43:]) / 4 / 1024))
            return play(step, jobs)
        t.answer = answer
        for _ in range(relearn.UPDATES):
            t.update(save=False)
    kinds = {"RY": np.arange(42) % 12 < 6, "RZ": np.arange(42) % 12 >= 6}
    slope, exact, noise, cross, cross_exact, cross_noise = map(np.concatenate, (slope, exact, noise, cross, cross_exact, cross_noise))

    def summary(m, e, s):
        m, e, s = m.ravel(), e.ravel(), s.ravel()
        return dict(number=len(m), rms=float(np.sqrt(np.mean(m ** 2))), exact_rms=float(np.sqrt(np.mean(e ** 2))), shot_noise=float(np.sqrt(np.mean(s ** 2))),
                    correlation=float(np.corrcoef(m, e)[0, 1]), slope=float(np.polyfit(e, m, 1)[0]), beyond_five_sigma=float((abs(m) > 5 * s).mean()))
    np.savez_compressed(ROOT / "results/shogi_quantum_rz.npz", measured=slope[:, kinds["RZ"]].astype(np.float32), exact=exact[:, kinds["RZ"]].astype(np.float32))
    out = {k: summary(slope[:, w], exact[:, w], noise[:, w]) for k, w in kinds.items()}
    far = abs(np.arange(42)[:, None] % 6 - np.arange(6))                    # distance from the turned qubit to the qubit we look at
    out["other qubits"] = {str(d): summary(cross[:, far == d], cross_exact[:, far == d], cross_noise[:, far == d]) for d in range(1, 4)}
    return dict(all=compare(*map(np.concatenate, rest)), slopes=out)


def bits(a):
    out = dict(games=games(), training=training())
    (ROOT / "results/shogi_quantum_bits.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# -- entanglement ---------------------------------------------------------------------------------------------------
PAULI = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
TURN = {1: (0, -np.pi / 2), 2: (-np.pi / 2, -np.pi / 2), 3: (0, 0)}          # RZ, then RY, that bring X, Y, Z to the measured axis


def tilted(entangle):
    """The circuit of a board, then RZ and RY on every qubit to choose what is measured. 42 + 12 parameters."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    board = circuit(6, 3, entangle).remove_final_measurements(inplace=False)
    b, qc = ParameterVector("b", 12), QuantumCircuit(6)
    qc.compose(board, inplace=True)
    for q in range(6):
        qc.rz(b[q], q), qc.ry(b[6 + q], q)
    qc.measure_all()
    return qc


def pair(psi, q):
    """Density matrix of qubits q and q + 1."""
    t = np.moveaxis(psi.reshape([2] * 6), (5 - q, 4 - q), (0, 1)).reshape(4, -1)
    return t @ t.conj().T


def crossed(r):
    return r.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)


def witness(psi):
    """The neighbouring pair whose partial transpose is most negative, and the operator w[i, j] sigma_i x sigma_j whose mean is that
    eigenvalue. On any state that is not entangled its mean is at least 0 (Peres, Horodecki)."""
    low = [np.linalg.eigh(crossed(pair(psi, q))) for q in range(5)]
    q = int(np.argmin([x[0][0] for x in low]))
    v = low[q][1][:, 0]
    op = crossed(np.outer(v, v.conj()))
    w = np.array([[np.trace(op @ np.kron(x, y)).real / 4 for y in PAULI] for x in PAULI])
    return q, w, float(low[q][0][0])


def witnessed(a):
    """Fixed before the run: the boards after the first 19 moves that the circuits decided in the ten games, all four circuits each,
    for each the pair that is most entangled in theory. The control is the same with the CZ gates left out."""
    from quantumshogi.engine import open_player_device
    net = primed()
    ds = [d for d in decisions(json.loads(MATCH.read_text())) if d["row"][d["moves"].index(d["played"])] >= 0][:19]
    angles = net.angles([d["now"].push(d["played"]) for d in ds]).reshape(-1, 42)
    plan = [witness(p) for p in state(angles, 6, 3)]
    bases = [(x, y) for x in (1, 2, 3) for y in (1, 2, 3)]                   # x on qubits 0, 2, 4 and y on 1, 3, 5
    tail = np.array([np.array([TURN[xy[q % 2]] for q in range(6)]).T.ravel() for xy in bases])
    params = np.concatenate([np.concatenate([np.repeat(x[None], 9, 0), tail], 1) for x in angles])
    dev = open_player_device(a.device, max_execution_time=120)
    jobs = [(("tilted", e), tilted(e), params) for e in (True, False)]
    name = re.sub(r"[^A-Za-z0-9_]", "", a.device.replace("ibm:", ""))
    log = ROOT / f"runs/hw_witness_{name}.json"
    if hasattr(dev, "submit"):
        if log.exists():                                                    # sent before: only collect
            x = json.loads(log.read_text())
            job, layout = dev.attach(x["job"]), x["layout"]
        else:
            job, layout = dev.submit(jobs, a.shots)
            log.write_text(json.dumps(dict(job=job.job_id(), layout=layout)))
        found, ident = dev.gather(job, jobs, layout, a.shots), job.job_id()
    else:
        found, ident = dev.run(jobs, a.shots), None
    counts = [np.array([np.bincount(b @ (1 << np.arange(6)), minlength=64) for b in f]).reshape(-1, 9, 64) for f in found]
    if ident:
        np.savez_compressed(ROOT / f"results/shogi_witness_bits_{name}.npz", intact=counts[0].astype(np.uint16), without_cz=counts[1].astype(np.uint16), job=ident)
    out = dict(device=a.device, job=ident, shots=a.shots, seconds=getattr(dev, "qpu_seconds", 0), pairs=[q for q, _, _ in plan], theory=[x for _, _, x in plan])
    for key, got in zip(("intact", "without CZ"), counts):
        mean, error = [], []
        for (q, w, _), n in zip(plan, got):
            total, var = w[0, 0], 0.0
            for (x, y), m in zip(bases, n):
                i, j = (x, y) if q % 2 == 0 else (y, x)                      # bases of qubits q and q + 1
                f = w[i, j] * Z[:, q] * Z[:, q + 1] + w[i, 0] * Z[:, q] / 3 + w[0, j] * Z[:, q + 1] / 3
                share = m / m.sum()
                total, var = total + share @ f, var + (share @ f ** 2 - (share @ f) ** 2) / m.sum()
            mean.append(float(total)), error.append(float(var ** .5))
        t = np.array(mean) / error
        out[key] = dict(mean=mean, error=error, beyond=int((t < -5).sum()), below_zero=int((t < 0).sum()), worst=float(t.max()), best=float(t.min()))
        print(key, "of", len(mean), ":", {k: v for k, v in out[key].items() if k not in ("mean", "error")}, "average", np.mean(mean).round(3), "theory", np.mean(out["theory"]).round(3), "typical error", np.mean(error).round(4))
    (ROOT / f"results/shogi_witness_{name}.json").write_text(json.dumps(out, indent=1))
    print(ident, out["seconds"], "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["bits", "witness"])
    ap.add_argument("--device", default="noisy:1")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--confirm", action="store_true", help="allow a real QPU job")
    a = ap.parse_args()
    if a.device.startswith("ibm:") and not a.confirm:
        sys.exit("This uses QPU time; add --confirm.")
    dict(bits=bits, witness=witnessed)[a.part](a)
