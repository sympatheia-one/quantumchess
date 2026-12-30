"""Minishogi: rules, circuit, learning, play. Two independent versions of everything that is easy to get wrong."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from quantumchess.devices import open_device
from quantumshogi import cli, learn, match, selfplay as sp
from quantumshogi.engine import FastDevice, QuantumPlayer, board_job, evaluate, heron_noise, open_player_device
from quantumshogi.match import ShogiMatch
from quantumshogi.net import FEATURES, Net, checkpoints, circuit, features, primed, probabilities
from quantumshogi.oracle import move_index, rules_oracle
from quantumshogi.rules import Game, Position, parse_fen


@pytest.fixture(scope="module")
def positions():
    rng, out, p = random.Random(7), [], Position()
    while len(out) < 400:
        if not p.legal_moves:
            p = Position()
        out.append(p)
        p = p.push(rng.choice(p.legal_moves))
    return out


@pytest.fixture(scope="module")
def small():
    g = np.random.default_rng(0)
    return Net(g.uniform(-0.1, 0.1, (2, FEATURES, 42)).astype(np.float32), g.uniform(-1, 1, (2, 64)).astype(np.float32))


# -- rules ------------------------------------------------------------------------------------------------------------
def test_perft():
    def count(p, d):
        return len(p.legal_moves) if d == 1 else sum(count(p.push(m), d - 1) for m in p.legal_moves)
    assert [count(Position(), d) for d in (1, 2, 3)] == [14, 181, 2512]


def test_compiled_rules_agree(positions):
    for p in positions:
        assert sorted(sp.legal_moves(p)) == sorted(p.legal_moves)
        assert parse_fen(p.fen) == p and len(features(p)) == 13
        rows = np.empty(32, np.int64)
        assert sorted(rows[:sp.features(sp.pack(p), rows)]) == sorted(features(p))


def test_against_an_independent_engine(positions):
    ff = pytest.importorskip("pyffish")
    for p in positions:
        ours, theirs = {p.uci(m) for m in p.legal_moves}, set(ff.legal_moves("minishogi", p.fen, []))
        assert ours <= theirs
        for extra in theirs - ours:             # pyffish leaves mating pawn drops to the caller; the rules forbid them
            fen = ff.get_fen("minishogi", p.fen, [extra])
            assert extra.startswith("P@") and not ff.legal_moves("minishogi", fen, []) and parse_fen(fen).in_check


def test_repetition_and_perpetual_check():
    g = Game()
    for _ in range(3):
        for m in ("d1e2", "b5a4", "e2d1", "a4b5"):
            assert g.result() is None
            g.push(g.now.parse(m))
    assert g.result() == -1                     # fourth occurrence: the first player loses
    g = Game([parse_fen("3k1/5/5/5/K3R[-] w 0 1")])
    for i in range(3):
        for m in ("e1d1", "d5e5", "d1e1", "e5d5"):
            assert g.result() is None
            g.push(g.now.parse(m))
    assert g.result() == -1                     # and whoever kept giving check loses


@pytest.mark.parametrize("part", range(2))
def test_rules_oracle(positions, part):
    o, chosen = rules_oracle(), positions[part * 60:(part + 1) * 60:2]
    assert o.stats().qubits == 145
    for p, marked in zip(chosen, o.evaluate(chosen)):
        assert marked == sum(1 << move_index(m) for m in p.legal_moves)


# -- circuit ----------------------------------------------------------------------------------------------------------
def test_circuit_matches_qiskit_and_compiled_code(positions, small):
    from qiskit.quantum_info import Statevector
    a = small.angles(positions[:3])[0]
    for x in a:
        qc = circuit().remove_final_measurements(inplace=False).assign_parameters(x)
        assert np.allclose(Statevector(qc).probabilities(), probabilities(x, 6, 3)[0])
    fast = sp.evaluate(np.array([sp.pack(p) for p in positions[:50]]), *sp.player(small), sp.seeds(0, 1)[0])
    assert np.allclose(fast, small.values(positions[:50]), atol=1e-6)


def test_noise_model_matches_aer(positions, small):
    a = small.angles(positions[:8]).reshape(-1, 42)[:8]
    bits = open_device("noisy:10").run([board_job(small, a)], 20000)[0] @ (1 << np.arange(6))
    for x, b in zip(a, bits):
        p = np.empty(64)
        sp.noisy_probabilities(x.astype(float), 6, 3, 0, heron_noise(10), p)
        assert p.sum() == pytest.approx(1)
        assert abs(np.bincount(b, minlength=64) / 20000 - p).sum() / 2 < 0.045


@pytest.mark.parametrize("kind", (0, 1))
def test_fault_by_fault_sampling_matches_the_density_matrix(kind):
    a, p, out = np.random.default_rng(1).uniform(-3, 3, 42), np.empty(64), np.empty(100_000, np.int64)
    sp.noisy_probabilities(a, 6, 3, kind, heron_noise(10), p)
    sp.noisy_shots(a, 6, 3, kind, heron_noise(10), sp.seeds(2, 1)[0], out)
    chi2 = ((np.bincount(out, minlength=64) - 1e5 * p) ** 2 / (1e5 * p)).sum()
    assert chi2 < 120                           # 63 degrees of freedom: 1 in 20,000 by chance


@pytest.mark.parametrize("kind", range(4))
def test_gradients(kind):
    g = np.random.default_rng(kind)
    a, c = g.uniform(-2, 2, 42), g.uniform(-0.3, 0.3, 64 if kind < 2 else 43)
    da, dc, h = np.empty(42), np.empty(len(c)), (np.pi / 2 if kind < 2 else 1e-5)
    f = lambda x: sp.value_and_gradient(x, c, 6, 3, kind, np.empty(42), np.empty(len(c)))
    sp.value_and_gradient(a, c, 6, 3, kind, da, dc)
    shift = [(f(a + h * e) - f(a - h * e)) / (2 if kind < 2 else 2 * h) for e in np.eye(42)]
    assert np.allclose(shift, da, atol=1e-8)


# -- learning ---------------------------------------------------------------------------------------------------------
def test_measured_gradient_is_unbiased_even_with_four_shots(small):
    a, c, R = small.angles([Position()])[0, 0], small.c[0], 4000
    da, dc = np.empty(42), np.empty(64)
    v = sp.value_and_gradient(a.astype(float), c.astype(float), 6, 3, 0, da, dc)
    dev = open_player_device("sim:0", seed=3)
    index = dev.run([board_job(small, np.tile(learn.stencil(a), (R, 1)))], 4)[0] @ (1 << np.arange(6))
    got = [learn.gradients(x, 0.5, c)[:2] for x in index.reshape(R, 85, 4)]
    for k, want in enumerate((2 * (v - 0.5) * da, 2 * (v - 0.5) * dc)):
        x = np.array([g[k] for g in got])
        assert np.all(abs(x.mean(0) - want) < 5 * x.std(0) / np.sqrt(R) + 1e-3)


def test_self_play_learns():
    learner = sp.Learner(0, games=64)
    before = learner.net()
    for _ in range(8):
        learner.collect(100)
        learner.fit(200)
    s, _ = sp.matches((100, sp.player(learner.net())), (100, sp.player(before)), 200)
    assert s.mean() > 0.6


def test_shipped_rounds_get_stronger():
    rounds = [Net.load(p) for p in checkpoints().values()]
    assert len(rounds) >= 5 and rounds[-1].members == 4
    s = [sp.matches((100, sp.player(net)), (1, sp.player()), 200)[0].mean() for net in (rounds[0], rounds[2], rounds[-1])]
    assert s[0] < 0.5 < s[1] < s[2] and s[2] > 0.95


def test_trainer_is_resumable(tmp_path):
    net = primed(0)
    kw = dict(games=2, batch=2, shots=8)
    learn.Trainer.start(tmp_path / "t.json", "sim:1", net, **kw)
    for _ in range(3):                                          # a new process for every update
        two = learn.Trainer(tmp_path / "t.json")
        two.update()
    assert int(two.brain["step"]) == 3 and two.spent > 6 and len(two.state["calls"]) == 3
    assert not np.array_equal(two.brain["W"], net.W)


# -- play -------------------------------------------------------------------------------------------------------------
def test_player_takes_a_mate_and_values_come_with_errors():
    g = Game([parse_fen("k4/2R2/1G3/5/4K[G] w 0 1")])
    t = QuantumPlayer(open_player_device("sim:1"), shots=32).think(g)
    p = g.now.push(t.move)
    assert p.in_check and not p.legal_moves and t.scored[0].value == 1
    t = QuantumPlayer(open_player_device("sim:1"), shots=32, replies=2).think(Game())
    assert t.circuits > 14 * 4 and t.scored[0].error > 0


def test_all_devices_agree_without_noise(positions):
    net, some = primed(), positions[:4]
    exact = net.values(some)
    for spec in ("ideal", "sim:0"):
        v, e, _ = evaluate(net, open_player_device(spec), some, 4000)
        assert np.all(abs(v - exact) < 5 * e + 1e-3)


def test_match_file_survives_restarts(tmp_path):
    f = tmp_path / "g.json"
    ShogiMatch.new(f, "sim:1", shots=16).human_move("b1b2")
    t = ShogiMatch(f).quantum_move()
    m = ShogiMatch(f)
    assert len(m.game.moves) == 2 and m.human_to_move and m.game.positions[1].uci(t.move) == m.state["plies"][1]["move"]
    assert "bits" not in json.loads(f.read_text())["calls"][0]
    with pytest.raises(ValueError):
        m.human_move("b1b2")


class Queue(FastDevice):
    """A shared machine: a job is queued the first time anyone asks, then done. Jobs outlive the process."""
    jobs, is_local, qpu_seconds = {}, False, 0.0

    def submit(self, jobs, shots):
        job = SimpleNamespace(bits=FastDevice("x", seed=len(Queue.jobs))._run(jobs, shots), name=f"job{len(Queue.jobs)}", asked=0)
        job.job_id = lambda: job.name
        job.status = lambda: setattr(job, "asked", job.asked + 1) or ("QUEUED" if job.asked == 1 else "DONE")
        Queue.jobs[job.name] = job
        return job, [[len(p), 1] for _, _, p in jobs]

    def attach(self, name):
        return Queue.jobs[name]

    def gather(self, job, jobs, layout, shots):
        self.qpu_seconds += 2.5
        return job.bits


def test_calibration_file_and_folding(tmp_path):
    from quantumchess.devices import calibration
    f = tmp_path / "c.json"
    f.write_text(json.dumps({k: v for k, v in calibration("FakePittsburgh").items() if k != "backend"}))
    assert np.allclose(open_player_device(f"sim:2@{f}")._noise, heron_noise(2))
    once, thrice = heron_noise(1), open_player_device("sim:1+fold3")._noise
    assert np.isclose(1 - thrice[1], (1 - once[1]) ** 3) and thrice[2] > 2.9 * once[2] and thrice[4] == once[4]


def test_no_job_is_lost_or_sent_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(match, "open_player_device", lambda spec, **kw: Queue(spec))
    Queue.jobs = {}
    ShogiMatch.new(tmp_path / "g.json", "ibm:x", shots=16, human="second", budget=2.0)
    with pytest.raises(match.Pending):
        ShogiMatch(tmp_path / "g.json").quantum_move(wait=False)
    ShogiMatch(tmp_path / "g.json").quantum_move(wait=False)                # a new process collects the job
    assert len(Queue.jobs) == 1
    m = ShogiMatch(tmp_path / "g.json")
    m.human_move(m.game.now.uci(m.game.now.legal_moves[0]))
    with pytest.raises(match.BudgetSpent):
        m.quantum_move(wait=False)
    Queue.jobs = {}
    learn.Trainer.start(tmp_path / "t.json", "ibm:x", primed(0), games=2, batch=2, shots=8)
    done = 0
    while done < 3:
        try:
            learn.Trainer(tmp_path / "t.json").update(wait=False)
            done += 1
        except match.Pending:
            pass
    t = learn.Trainer(tmp_path / "t.json")
    assert len(Queue.jobs) == 3 and int(t.brain["step"]) == 3 and t.spent == 7.5


def test_jobs_run_through_the_ibm_code_path():
    """IBM's own simulated Heron, the tiling and the decoding used on hardware."""
    net = primed().member(0)
    dev = open_player_device("fake:FakePittsburgh")
    dev.tile = False
    v, e, _ = evaluate(net, dev, [Position()], 400)
    assert abs(v[0] - net.values([Position()])[0]) < 6 * e[0] + 0.1


def test_command_line(tmp_path, capsys):
    f = str(tmp_path / "x.json")
    cli.main(["play", f, "--shots", "16", "--move", "b1b2", "--no-wait"])
    out = capsys.readouterr().out
    assert "it plays" in out and "your move" in out
    with pytest.raises(SystemExit):
        cli.main(["play", str(tmp_path / "y.json"), "--device", "ibm:least_busy"])
