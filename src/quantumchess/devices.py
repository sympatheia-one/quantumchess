"""Where circuits run: ideal simulation, a tunable Heron noise model, or a real QPU.

    ideal                     exact gates, finite shots
    noisy:3                   Heron r3 calibration with every error rate multiplied by 3
    noisy:1@FakeTorino        same, using another calibration snapshot
    coin                      no quantum device at all: fair random bits (null hypothesis)
    fake:FakePittsburgh       per-qubit Heron snapshot through the *hardware* code path
    ibm:ibm_pittsburgh        real QPU by name
    ibm:least_busy            real QPU, least busy

Append `+foldK` (K odd) to replace every CZ by K CZs. That is the noise knob on real hardware:
the logical circuit is unchanged while two-qubit noise grows about K-fold.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager

SEEDS = range(8)
MAX_QUBITS = 155      # usable qubits on the Heron systems we have access to


@dataclass
class CircuitCost:
    qubits: int
    cz: int
    depth_2q: int
    duration_us: float
    est_fidelity: float


@dataclass
class Device:
    label: str
    fold: int = 1
    shots_used: int = 0
    circuits_run: int = 0
    _compiled: dict = field(default_factory=dict, repr=False)

    cz_error = 0.0

    def run(self, jobs, shots: int) -> list[np.ndarray]:
        """jobs: [(key, circuit, params)], params 1-D or [rows, P]. Returns [rows, shots, bits]."""
        jobs = [(k, c, np.atleast_2d(p) if np.size(p) else np.zeros((1, 0))) for k, c, p in jobs]
        rows = sum(len(p) for _, _, p in jobs)
        self.circuits_run += rows
        self.shots_used += rows * shots
        return self._run(jobs, shots) if jobs else []

    def compiled(self, key, circuit) -> QuantumCircuit:
        """Transpile once per circuit template; parameters are bound at run time."""
        if key not in self._compiled:
            self._compiled[key] = _fold(self._compile(circuit), self.fold)
        return self._compiled[key]

    def cost(self, key, circuit) -> CircuitCost:
        raise NotImplementedError


def _fold(qc: QuantumCircuit, fold: int) -> QuantumCircuit:
    if fold == 1:
        return qc
    if fold % 2 == 0:
        raise ValueError("fold must be odd")
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == "rzz":
            raise ValueError("folding needs a CZ-only circuit; disable fractional gates")
        for _ in range(fold if inst.operation.name == "cz" else 1):
            out.append(inst)
    return out


def _best_transpile(circuit: QuantumCircuit, backend) -> QuantumCircuit:
    """Layout and routing are stochastic: keep the seed with the highest expected fidelity."""
    runs = [generate_preset_pass_manager(3, backend=backend, seed_transpiler=s).run(circuit) for s in SEEDS]
    return max(runs, key=lambda qc: target_fidelity(qc, backend.target))


def target_fidelity(qc: QuantumCircuit, target) -> float:
    """Product of (1 - error) over all gates and measurements, from calibration data."""
    log = 0.0
    for inst in qc.data:
        props = target[inst.operation.name] if inst.operation.name in target else {}
        p = props.get(tuple(qc.find_bit(q).index for q in inst.qubits)) if props else None
        if p is not None and p.error:
            log += np.log1p(-min(p.error, 0.999))
    return float(np.exp(log))


# -- local simulation ------------------------------------------------------------------------
@lru_cache(maxsize=None)
def calibration(name: str) -> dict:
    """Median error rates of a Heron snapshot shipped with qiskit-ibm-runtime."""
    from qiskit_ibm_runtime import fake_provider

    backend = getattr(fake_provider, name)()
    t = backend.target

    def median(gate, attr):
        vals = [getattr(p, attr) for p in t[gate].values() if p and getattr(p, attr) is not None]
        return float(np.median([v for v in vals if attr != "error" or v < 0.5]))

    return {"snapshot": name, "revision": f"Heron r{backend.processor_type['revision']}",
            "cz": median("cz", "error"), "sx": median("sx", "error"), "readout": median("measure", "error"),
            "t1": float(np.median([q.t1 for q in t.qubit_properties if q.t1])),
            "t2": float(np.median([q.t2 for q in t.qubit_properties if q.t2])),
            "durations": {g: median(g, "duration") for g in ("cz", "sx", "x")}, "backend": backend}


@dataclass
class LocalDevice(Device):
    """Aer density-matrix simulation. noise=0 is ideal, 1 is the calibration snapshot.

    Noise: depolarising after every gate, thermal relaxation while idling, and symmetric
    readout flips. `noise` multiplies all error rates and divides T1 and T2.
    """
    noise: float = 0.0
    snapshot: str = "FakePittsburgh"
    seed: int = 0

    def __post_init__(self):
        from qiskit_aer import AerSimulator

        self._rng = np.random.default_rng(self.seed)
        self.cal = calibration(self.snapshot) if self.noise else None
        self.cz_error = min(self.noise * self.cal["cz"] * self.fold, 0.5) if self.noise else 0.0
        self._sim = AerSimulator(method="density_matrix" if self.noise else "statevector",
                                 noise_model=self._noise_model() if self.noise else None,
                                 max_parallel_threads=1)

    def _noise_model(self):
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

        nm = NoiseModel(basis_gates=["cz", "sx", "x", "rz"])
        one = min(2 * self.noise * self.cal["sx"], 1.0)        # average gate error -> depolarising parameter
        two = min(4 / 3 * self.noise * self.cal["cz"], 1.0)
        ro = min(self.noise * self.cal["readout"], 0.5)
        nm.add_all_qubit_quantum_error(depolarizing_error(one, 1), ["sx", "x"])
        nm.add_all_qubit_quantum_error(depolarizing_error(two, 2), ["cz"])
        nm.add_all_qubit_readout_error(ReadoutError([[1 - ro, ro], [ro, 1 - ro]]))
        return nm

    def _compile(self, circuit):
        if not self.noise:
            return generate_preset_pass_manager(1, basis_gates=["cz", "sx", "x", "rz"], seed_transpiler=0).run(circuit)
        return _compact(_best_transpile(circuit, self.cal["backend"]))

    def compiled(self, key, circuit):
        if key not in self._compiled:
            qc = _fold(self._compile(circuit), self.fold)
            if self.noise:
                qc = self._idle_noise(qc)
            self._compiled[key] = qc
        return self._compiled[key]

    def _idle_noise(self, qc):
        """Schedule as late as possible and turn every idle gap into thermal relaxation."""
        from qiskit_aer.noise import thermal_relaxation_error

        t1 = self.cal["t1"] / self.noise
        t2 = min(self.cal["t2"] / self.noise, 2 * t1)
        until_end = [0.0] * qc.num_qubits     # time from the start of each qubit's next gate to the end
        backwards = []
        for inst in reversed(qc.data):
            if inst.operation.name == "barrier":
                continue
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            start = max(until_end[q] for q in qubits)
            for q in qubits:
                if (gap := start - until_end[q]) > 1e-12:
                    idle = thermal_relaxation_error(t1, t2, gap).to_instruction()
                    idle.label = f"idle {gap:.4e}"
                    backwards.append((idle, [q], []))
                until_end[q] = start + self.cal["durations"].get(inst.operation.name, 0.0)
            backwards.append((inst.operation, qubits, inst.clbits))
        out = qc.copy_empty_like()
        for op, qubits, clbits in reversed(backwards):
            out.append(op, qubits, clbits)
        return out

    def _run(self, jobs, shots):
        circuits, binds = [], []
        for key, qc, params in jobs:
            isa = self.compiled(key, qc)
            circuits.append(isa)
            binds.append({p: params[:, i].tolist() for i, p in enumerate(qc.parameters)} if params.shape[1] else {})
        result = self._sim.run(circuits, parameter_binds=binds, shots=shots, memory=True,
                               seed_simulator=int(self._rng.integers(2 ** 31))).result()
        if not result.success:
            raise RuntimeError(result.status)
        out, pos = [], 0
        for key, qc, params in jobs:
            nbits = qc.num_clbits
            rows = [np.array([int(h, 16) for h in result.results[pos + r].data.memory]) for r in range(len(params))]
            pos += len(params)
            out.append(((np.array(rows)[:, :, None] >> np.arange(nbits)) & 1).astype(np.uint8))
        return out

    def cost(self, key, circuit):
        qc = self.compiled(key, circuit)
        two = lambda i: len(i.qubits) == 2
        cz, sx = qc.count_ops().get("cz", 0), qc.count_ops().get("sx", 0) + qc.count_ops().get("x", 0)
        cal = self.cal or {"cz": 0, "sx": 0, "readout": 0}
        lam = self.noise
        fid = (1 - min(lam * cal["cz"], 1)) ** cz * (1 - min(lam * cal["sx"], 1)) ** sx * (
            1 - min(lam * cal["readout"], 1)) ** qc.num_clbits
        return CircuitCost(qc.num_qubits, cz, qc.depth(two), 0.0, float(fid))


@dataclass
class CoinDevice(Device):
    """Null hypothesis: every circuit is answered with fair coin flips."""
    seed: int = 0

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    def _run(self, jobs, shots):
        return [self._rng.integers(0, 2, (len(p), shots, qc.num_clbits), dtype=np.uint8) for _, qc, p in jobs]


def _compact(qc: QuantumCircuit) -> QuantumCircuit:
    """Drop idle physical qubits so a 156-qubit circuit simulates as a 5-qubit one."""
    used = sorted({qc.find_bit(q).index for inst in qc.data if inst.operation.name != "barrier" for q in inst.qubits})
    out = QuantumCircuit(len(used), qc.num_clbits)
    where = {p: i for i, p in enumerate(used)}
    for inst in qc.data:
        out.append(inst.operation, [where[qc.find_bit(q).index] for q in inst.qubits],
                   [qc.find_bit(c).index for c in inst.clbits])
    return out


# -- tiling ------------------------------------------------------------------------------------
def placements(isa: QuantumCircuit, target, limit: int, max_qubits: int = MAX_QUBITS,
               candidates: int = 4000) -> list[dict[int, int]]:
    """Disjoint relabellings {compiled qubit: physical qubit} of a compiled circuit.

    Every copy sits on calibrated couplers, so no copy needs routing. Copies are picked
    greedily by expected fidelity, best first; the compiled layout itself is always available.
    """
    import itertools

    import rustworkx as rx

    used = sorted({isa.find_bit(q).index for inst in isa.data if inst.operation.name != "barrier" for q in inst.qubits})
    node = {q: i for i, q in enumerate(used)}
    pattern = rx.PyGraph()
    pattern.add_nodes_from(used)
    ops = [(inst.operation.name, tuple(isa.find_bit(q).index for q in inst.qubits))
           for inst in isa.data if inst.operation.name != "barrier"]
    pattern.add_edges_from_no_data(sorted({(min(node[a], node[b]), max(node[a], node[b]))
                                           for _, (a, *rest) in ops for b in rest}))
    chip = rx.PyGraph(multigraph=False)
    chip.add_nodes_from(range(target.num_qubits))
    chip.add_edges_from_no_data([(a, b) for a, b in target.build_coupling_map().get_edges() if a < b])

    def log_fidelity(place):
        total = 0.0
        for name, qubits in ops:
            props = target[name] if name in target else None
            p = props.get(tuple(place[q] for q in qubits)) if props else None
            if props and p is None and len(qubits) == 2:      # stored in the other direction only
                p = props.get(tuple(place[q] for q in reversed(qubits)))
            if p is not None and p.error:
                total += np.log1p(-min(p.error, 0.999))
        return total

    def relabel(mapping):       # chip node -> pattern node
        return {used[pat]: c for c, pat in mapping.items()}

    # VF2 enumerates neighbouring matches first; random chip relabelling spreads them out.
    found = [{q: q for q in used}]
    rng = np.random.default_rng(0)
    for _ in range(8):
        perm = rng.permutation(target.num_qubits)
        shuffled = rx.PyGraph(multigraph=False)
        shuffled.add_nodes_from(range(target.num_qubits))
        shuffled.add_edges_from_no_data([(int(perm[a]), int(perm[b])) for a, b in chip.edge_list()])
        back = np.argsort(perm)
        for m in itertools.islice(rx.vf2_mapping(shuffled, pattern, subgraph=True, induced=False), candidates // 8):
            found.append(relabel({int(back[c]): pat for c, pat in m.items()}))
    # A copy is only useful if it is not much worse than the best one.
    scored = sorted(((log_fidelity(p), i) for i, p in enumerate(found)), reverse=True)
    floor = scored[0][0] * 2 - 0.05
    unique = {frozenset(found[i].values()): i for score, i in reversed(scored) if score >= floor}
    good = [i for score, i in scored if score >= floor and unique[frozenset(found[i].values())] == i]
    sets = {i: set(found[i].values()) for i in good}

    def pack(order):
        taken, out = set(), []
        for i in order:
            if len(out) < limit and len(taken) + len(sets[i]) <= max_qubits and not sets[i] & taken:
                out.append(i)
                taken |= sets[i]
        return out

    best = pack(good)                                         # best copies first
    if len(best) < min(limit, max_qubits // len(used)) and len(good) <= 2000:
        clash = {i: {j for j in good if j != i and sets[i] & sets[j]} for i in good}
        left, order = set(good), []
        while left:                                           # or as many as fit: least-conflicting copy first
            i = min(left, key=lambda i: (len(clash[i] & left), good.index(i)))
            order.append(i)
            left -= clash[i] | {i}
        best = max(best, pack(order), key=len)
    return [found[i] for i in best]


def tile_circuit(isa: QuantumCircuit, places) -> QuantumCircuit:
    """Copies of `isa` side by side; parameters are ordered copy by copy."""
    from qiskit.circuit import ParameterVector

    P, bits = isa.num_parameters, isa.num_clbits
    big = QuantumCircuit(isa.num_qubits, name=f"{isa.name}_x{len(places)}")
    from qiskit import ClassicalRegister
    big.add_register(ClassicalRegister(bits * len(places), "meas"))
    x = ParameterVector("t", P * len(places))
    for c, place in enumerate(places):
        copy = isa.assign_parameters([x[c * P + i] for i in range(P)]) if P else isa
        for inst in copy.data:
            if inst.operation.name == "barrier":
                continue
            big.append(inst.operation, [place[copy.find_bit(q).index] for q in inst.qubits],
                       [c * bits + copy.find_bit(b).index for b in inst.clbits])
    return big


# -- IBM Quantum -------------------------------------------------------------------------------
@dataclass
class RuntimeDevice(Device):
    """Qiskit Runtime Sampler: real QPUs, or a fake backend through the same code path."""
    backend: object = None
    mode: object = None                 # Session/Batch, or None for plain jobs
    tile: bool = True                   # run many copies of a small circuit side by side
    max_execution_time: int | None = 300
    log: Path = Path("runs/ibm_jobs.jsonl")
    qpu_seconds: float = 0.0

    def __post_init__(self):
        from qiskit_ibm_runtime import Sampler

        self.is_local = not hasattr(self.backend, "service")
        errs = [p.error for p in self.backend.target["cz"].values() if p and p.error is not None and p.error < 0.5]
        self.cz_error = float(np.median(errs)) * self.fold
        self._sampler = Sampler(mode=self.mode or self.backend)
        opt = self._sampler.options
        if not self.is_local:
            # suppression that acts per shot, so it is valid for sampled moves
            opt.dynamical_decoupling.enable = True
            opt.dynamical_decoupling.sequence_type = "XY4"
            opt.twirling.enable_gates = True
            opt.twirling.enable_measure = True
            opt.max_execution_time = self.max_execution_time
            opt.environment.job_tags = ["quantumchess"]

    def _compile(self, circuit):
        if circuit.num_qubits > MAX_QUBITS:
            raise ValueError(f"{circuit.name} needs {circuit.num_qubits} qubits; the limit is {MAX_QUBITS}")
        return _best_transpile(circuit, self.backend)

    def _tiled(self, key, circuit, rows):
        """(tiled circuit, copies): as many disjoint copies as useful, at most `rows`."""
        rows = min(rows, MAX_QUBITS // circuit.num_qubits)
        if (key, "tiled", rows) not in self._compiled:
            places = placements(self.compiled(key, circuit), self.backend.target, limit=rows)
            self._compiled[key, "tiled", rows] = (tile_circuit(self.compiled(key, circuit), places), len(places))
        return self._compiled[key, "tiled", rows]

    def submit(self, jobs, shots):
        """Send one Runtime job. Returns (job, layout); layout is plain data, enough to read the result later.

        Multi-row jobs are tiled over the chip to save QPU time.
        """
        plan, layout = [], []
        for key, qc, params in jobs:
            copies = 1
            rows = len(params)
            if self.tile and rows > 3:
                big, copies = self._tiled(key, qc, rows)
                full = -(-rows // copies)
                params = np.concatenate([params, np.repeat(params[-1:], full * copies - rows, axis=0)]).reshape(full, -1)
                key, qc = (key, "tiled", rows), big
            plan.append((key, qc, params))
            layout.append([rows, copies])
        return self._submit(plan, shots), layout

    def gather(self, job, jobs, layout, shots):
        """Wait for `job` and undo the tiling. `layout` must be the one returned by submit."""
        result, out = job.result(), []
        if not self.is_local:
            try:
                self.qpu_seconds += float(job.usage())
            except Exception:  # usage is informational; never lose results over it
                pass
        for (_, qc, _), (rows, copies), pub in zip(jobs, layout, result):
            bits = pub.data.meas.to_bool_array(order="little").astype(np.uint8)
            got = bits.shape[-2]                    # twirled jobs run at least 64 shots, whatever was asked for
            if got < shots or bits.shape[-1] != copies * qc.num_clbits:
                raise RuntimeError(f"asked for {shots} shots of {copies} copies, got an array of shape {bits.shape}")
            out.append(bits.reshape(-1, got, copies, qc.num_clbits).transpose(0, 2, 1, 3)
                       .reshape(-1, got, qc.num_clbits)[:rows, :shots])
        return out

    def attach(self, job_id: str):
        """A job submitted earlier, possibly by another process."""
        return self.backend.service.job(job_id)

    def _run(self, jobs, shots):
        job, layout = self.submit(jobs, shots)
        return self.gather(job, jobs, layout, shots)

    def compiled(self, key, circuit):
        # tiled circuits are already in ISA form
        return circuit if len(key) > 1 and key[1] == "tiled" else super().compiled(key, circuit)

    def _submit(self, jobs, shots):
        pubs = []
        for key, qc, params in jobs:
            isa = self.compiled(key, qc)
            if params.shape[1]:
                order = {p: i for i, p in enumerate(qc.parameters)}
                params = params[:, [order[p] for p in isa.parameters]]
                pubs.append((isa, params))
            else:
                pubs.append((isa,))
        job = self._sampler.run(pubs, shots=shots)
        if not self.is_local:
            self._record(job, len(pubs), shots)
        return job

    def _record(self, job, pubs, shots):
        """Persist the job id before waiting, so results survive a lost connection."""
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a") as fh:
            fh.write(json.dumps({"job_id": job.job_id(), "backend": self.backend.name, "pubs": pubs,
                                 "shots": shots, "fold": self.fold, "submitted": time.time()}) + "\n")

    def cost(self, key, circuit):
        qc = self.compiled(key, circuit)
        two = lambda i: len(i.qubits) == 2
        used = {q for inst in qc.data for q in inst.qubits}
        dur = qc.estimate_duration(self.backend.target, unit="u")
        return CircuitCost(len(used), qc.count_ops().get("cz", 0), qc.depth(two), float(dur),
                           target_fidelity(qc, self.backend.target))


def open_device(spec: str, *, seed: int = 0, max_execution_time: int | None = 300) -> Device:
    """Parse a device string (see module docstring)."""
    base, _, fold = spec.partition("+fold")
    fold = int(fold or 1)
    kind, _, arg = base.partition(":")
    if kind == "ideal":
        return LocalDevice("ideal", fold=fold, seed=seed)
    if kind == "coin":
        return CoinDevice("coin", seed=seed)
    if kind == "noisy":
        scale, _, snap = arg.partition("@")
        return LocalDevice(spec, fold=fold, noise=float(scale or 1), snapshot=snap or "FakePittsburgh", seed=seed)
    if kind == "fake":
        from qiskit_ibm_runtime import fake_provider
        return RuntimeDevice(spec, fold=fold, backend=getattr(fake_provider, arg or "FakePittsburgh")(), tile=False)
    if kind == "ibm":
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()
        backend = (service.least_busy(operational=True, simulator=False, min_num_qubits=133)
                   if arg in ("", "least_busy") else service.backend(arg))
        return RuntimeDevice(f"ibm:{backend.name}" + (f"+fold{fold}" if fold > 1 else ""), fold=fold,
                             backend=backend, max_execution_time=max_execution_time)
    raise ValueError(f"unknown device {spec!r}")
