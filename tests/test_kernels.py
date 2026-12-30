import itertools

import numpy as np
import pytest
from qiskit.quantum_info import Pauli, Statevector

from quantumchess.kernels import AmplitudeKernel, DuelKernel, Slate


def outcomes(circuit, params=()):
    qc = circuit.assign_parameters(params) if len(params) else circuit
    qc = qc.remove_final_measurements(inplace=False)
    n = qc.num_qubits
    return Statevector(qc).probabilities(), ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


@pytest.mark.parametrize("n,copies,k", list(itertools.product((2, 3, 4), (1, 2), (0, 1, 2))))
def test_amplitude_kernel_samples_the_policy_exactly(n, copies, k):
    rng = np.random.default_rng(n * 10 + k)
    logits = rng.normal(size=2 ** n - 1)
    logits[::3] = -np.inf                                     # illegal
    slate = Slate(list(range(len(logits))), logits)
    kernel = AmplitudeKernel(n=n, iterations=k, readout_copies=copies)
    (_, qc, params), = kernel.jobs([slate])
    probs, bits = outcomes(qc, params)
    got = np.zeros(2 ** n)
    for p, b in zip(probs, bits):
        for j in kernel.decode(b[None], slate):
            got[j] += p
    want = kernel.probabilities(slate)
    assert got.sum() == pytest.approx(kernel.flag_probability(slate, k))
    assert np.allclose(got / got.sum(), want / want.sum())
    assert np.allclose(got[want == 0], 0)                     # illegal moves are never accepted


@pytest.mark.parametrize("kernel", [DuelKernel(), DuelKernel(True), DuelKernel(True, True)], ids=lambda k: k.name)
@pytest.mark.parametrize("target", range(4))
def test_duel_finds_the_best_with_certainty(kernel, target):
    logits = np.zeros(4)
    logits[target] = 1
    slate = Slate("abcd", logits)
    (_, qc, _), = kernel.jobs([slate])
    probs, bits = outcomes(qc)
    ok = probs > 1e-12
    assert set(kernel.decode(bits[ok], slate)) == {target}
    assert len(kernel.decode(bits[ok], slate)) == ok.sum()    # nothing discarded without noise


@pytest.mark.parametrize("target", range(4))
def test_422_detects_every_single_qubit_fault(target):
    """A Pauli on one qubit, after any one-qubit gate, is either harmless or discarded."""
    kernel, logits = DuelKernel(True), np.zeros(4)
    logits[target] = 1
    slate = Slate("abcd", logits)
    qc = kernel.circuit(target).remove_final_measurements(inplace=False)
    for cut, inst in enumerate(qc.data):
        if len(inst.qubits) > 1:
            continue
        for p in "XYZ":
            faulty = qc.copy_empty_like()
            for i, other in enumerate(qc.data):
                faulty.append(other)
                if i == cut:
                    faulty.append(Pauli(p), inst.qubits)
            probs, bits = outcomes(faulty)
            assert set(kernel.decode(bits[probs > 1e-12], slate)) <= {target}
