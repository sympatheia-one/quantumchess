"""The correspondence match: nothing is lost, repeated or changed by stopping at any point."""
import json

import numpy as np
import pytest

from quantumchess import match as mt
from quantumchess.cli import main
from quantumchess.devices import LocalDevice, open_device


class Queue(LocalDevice):
    """A shared machine: a job is QUEUED the first time anyone asks, then DONE. Jobs outlive the process."""
    jobs, submitted, fail = {}, 0, False
    qpu_seconds, is_local = 0.0, False

    def submit(self, jobs, shots):
        Queue.submitted += 1
        job = Job(f"job{Queue.submitted}", LocalDevice("x", seed=Queue.submitted)._run(jobs, shots))
        Queue.jobs[job.name] = job
        return job, [[len(p), 1] for _, _, p in jobs]

    def attach(self, job_id):
        return Queue.jobs[job_id]

    def gather(self, job, jobs, layout, shots):
        self.qpu_seconds += 2.5
        return job.bits


class Job:
    def __init__(self, name, bits):
        self.name, self.bits, self.asked = name, bits, 0

    def job_id(self):
        return self.name

    def status(self):
        self.asked += 1
        return "ERROR" if Queue.fail else "QUEUED" if self.asked == 1 else "DONE"


@pytest.fixture(autouse=True)
def queue(monkeypatch):
    Queue.jobs, Queue.submitted, Queue.fail = {}, 0, False
    monkeypatch.setattr(mt, "open_device", lambda spec, **kw: Queue(spec))
    monkeypatch.setattr(mt.time, "sleep", lambda s: None)


@pytest.mark.parametrize("kernel", ["duel422", "amplitude"])
def test_interrupted_at_every_job_gives_the_same_move(tmp_path, kernel):
    whole = mt.Match.new(tmp_path / "a.json", "ibm:x", kernel=kernel)
    whole.human_move("e4")
    want, jobs = whole.quantum_move(), Queue.submitted
    Queue.submitted = 0
    mt.Match.new(tmp_path / "b.json", "ibm:x", kernel=kernel).human_move("e4")
    stops = 0
    while True:
        try:
            got = mt.Match(tmp_path / "b.json").quantum_move(wait=False)      # a new process each time
            break
        except mt.Pending:
            stops += 1
    assert stops == jobs and Queue.submitted == jobs                          # nothing sent twice
    assert (got.uci, got.candidates) == (want.uci, want.candidates)
    s = mt.Match(tmp_path / "b.json").state
    assert s["qpu_seconds"] == pytest.approx(2.5 * jobs) and len(s["plies"]) == 2


def test_failed_job_is_kept_until_retry(tmp_path):
    m = mt.Match.new(tmp_path / "a.json", "ibm:x", human="black")
    Queue.fail = True
    with pytest.raises(RuntimeError, match="--retry"):
        m.quantum_move()
    Queue.fail = False
    m = mt.Match(tmp_path / "a.json")
    assert m.drop_failed() == 1
    assert m.quantum_move().uci


def test_budget_stops_before_submitting(tmp_path):
    m = mt.Match.new(tmp_path / "a.json", "ibm:x", human="black", budget=5)
    with pytest.raises(mt.BudgetSpent):
        m.quantum_move()
    assert Queue.submitted == 2                                               # 2 x 2.5 s, then nothing more


def test_command_line(tmp_path, capsys):
    f = str(tmp_path / "g.json")
    with pytest.raises(SystemExit, match="--confirm"):
        main(["match", f, "--device", "ibm:x", "--move", "e4", "--no-wait"])
    assert Queue.submitted == 0
    for _ in range(12):
        main(["match", f, "--no-wait", "--confirm", "--html", str(tmp_path / "g.html"),
              *(["--move", "e4"] if not json.load(open(f))["plies"] else [])])
    out = capsys.readouterr().out
    assert "is queued" in out and "your move" in out and len(json.load(open(f))["plies"]) == 2
    main(["match", f, "--no-wait", "--confirm", "--move", "Ke5"])
    assert "not a legal move" in capsys.readouterr().out


def test_tiled_job_can_be_read_by_another_process():
    """Rows spread over copies of a circuit come back in order, using only the stored layout."""
    import numpy as np

    from quantumchess.devices import open_device
    from quantumchess.value_net import load_value_net
    net, shots, rows = load_value_net(), 32, 40
    params = np.tile(np.arange(rows)[:, None] / 100, (1, len(net.circuit.parameters)))
    dev = open_device("fake:FakePittsburgh")
    dev.tile, sent = True, {}

    class Pub:
        def __init__(self, p):                                 # every tile answers with its row number in binary
            copies = p.shape[1] // params.shape[1]
            index = np.round(p[:, :: params.shape[1]] * 100).astype(int)
            bits = (index[:, :, None] >> np.arange(6)) & 1
            self.bits = np.repeat(bits.reshape(len(p), 1, copies * 6), shots, axis=1).astype(bool)
            self.data = self.meas = self

        def to_bool_array(self, order):
            return self.bits

    def fake_submit(plan, n):
        sent["job"] = type("J", (), {"result": lambda self: [Pub(p) for _, _, p in plan]})()
        return sent["job"]

    dev._submit = fake_submit
    job = [(("value_net",), net.circuit, params)]
    _, layout = dev.submit(job, shots)
    assert layout[0][1] > 1                                    # really tiled
    out, = open_device("fake:FakePittsburgh").gather(sent["job"], job, json.loads(json.dumps(layout)), shots)
    assert (out @ (1 << np.arange(6)) == np.arange(rows)[:, None]).all()


def test_proof_job_survives_a_restart(tmp_path, monkeypatch):
    from quantumchess import proof
    monkeypatch.setattr(proof, "open_device", lambda spec, **kw: Queue(spec))
    f = tmp_path / "p.json"
    _, pending = proof.run(f, "ibm:x", wait=False)
    assert len(pending) == 2 and Queue.submitted == 2          # both noise levels queue together
    state, pending = proof.run(f, "ibm:x", wait=False)
    assert not pending and Queue.submitted == 2
    r = state["results"]["1"]["interference, k=2"]
    assert abs(r["right"] / r["shots"] - 0.945) < 0.02
    assert state["results"]["1"]["encoded duel, k=1"]["right"] == 4000
    assert "sigma" in proof.report(state)


def test_a_device_that_returns_more_shots_than_asked():
    """IBM rounds twirled jobs up to 64 shots; rows must stay rows."""
    from types import SimpleNamespace as NS
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.measure_all()
    rows, copies, asked, got = 7, 3, 32, 64
    want = np.arange(rows) % 4                                  # row r always answers r mod 4
    word = np.concatenate([want, np.full(2, want[-1])]).reshape(3, copies)
    bits = (word[:, None, :, None] >> np.arange(2) & 1).astype(bool).repeat(got, 1).reshape(3, got, copies * 2)
    job = NS(result=lambda: [NS(data=NS(meas=NS(to_bool_array=lambda order: bits)))])
    dev = open_device("fake:FakePittsburgh")
    out, = dev.gather(job, [(("x",), qc, None)], [[rows, copies]], asked)
    assert out.shape == (rows, asked, 2) and (out @ [1, 2] == want[:, None]).all()
    with pytest.raises(RuntimeError):
        dev.gather(job, [(("x",), qc, None)], [[rows, copies]], 128)
