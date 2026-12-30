"""The training on the QPU, done again from the bitstrings that IBM returned, and how strong the circuit was along the way.

    python scripts/shogi_relearn.py fetch                       # once, with the IBM account that ran the jobs; no processor time
    python scripts/shogi_relearn.py curve qpu                   # offline, from results/shogi_qpu_learning_bits.npz
    python scripts/shogi_relearn.py curve sim --seed 1          # the simulated QPU; `coin` is the control with random bits
    python scripts/shogi_relearn.py replay                      # offline: the QPU's bits, handed to the wrong circuits of each job

Every job was logged with a digest of the angles it carried. `fetch` starts from the untrained weights, feeds the returned bits to
the learning rule, and checks that the angles it computes for the next job have the logged digest, 120 times. So nothing but these
bits went into the weights. Stored are the counts of the two halves of the shots, which is all the learning rule looks at.

`replay` follows step 4 of M. Faryad's protocol, arXiv:2610.41268: does the device teach the player something that has nothing to do
with the circuits we sent, such as a drift from job to job or a bias of the readout? A second learner sees the same positions and
gets the same bits, but inside each job the answers are dealt to the circuits in random order. Fixed before the first run: 20
random orders, 120 jobs, 4,000 games against the greedy player. The bits teach through the circuits if the real order beats
all 20 (p = 1/21).
"""
import argparse
import copy
import functools
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from quantumshogi import selfplay as sp
from quantumshogi.learn import Trainer
from quantumshogi.net import Net, checkpoints

ROOT = Path(__file__).resolve().parents[1]
RUN, BITS = ROOT / "runs/hw_learn_ibm_kingston_8x8x1024x120.json", ROOT / "results/shogi_qpu_learning_bits.npz"
SETUP, UPDATES = dict(games=8, batch=8, shots=1024, lr=3e-3, copies=17), 120
DEVICE = dict(qpu="recorded", sim="sim:1@results/calibration_ibm_kingston.json", coin="coin")


class Recorded(Trainer):
    """A trainer whose QPU is a recording: `answer(step, jobs)` returns the bits of that job."""
    answer = None

    def journal(self, wait=True, on_wait=None):
        trainer = self

        class Tape:
            def run(self, jobs, shots):
                return [trainer.answer(int(trainer.brain["step"]), jobs)]
        return Tape() if self.answer else super().journal(wait, on_wait)


def trainer(folder, device, seed=0):
    start = Net.load(next(iter(checkpoints().values()))).member(0)
    return Recorded.start(Path(folder) / "t.json", device, start, seed=seed, budget=1e9, **SETUP)


def recording(shift=0):
    """The QPU's answers from the file, as bits. With `shift`, every circuit gets the answer meant for another one."""
    with np.load(BITS) as f:
        parts = np.split(f["counts"], np.cumsum(f["rows"])[:-1])

    def answer(step, jobs):
        assert len(jobs[0][2]) == len(parts[step]), "another number of circuits than on the QPU"
        word = np.array([[np.repeat(np.arange(64), half) for half in row] for row in parts[step]]).reshape(len(parts[step]), -1)
        return (np.roll(word, shift, 0)[..., None] >> np.arange(6) & 1).astype(np.uint8)
    return answer


def stored(name):
    return Net.load(ROOT / f"results/shogi_hw_learned_{name}_8x8x1024x120.npz")


def fetch(a):
    from quantumshogi.engine import open_player_device
    state = json.loads(RUN.read_text())
    dev, calls, counts = open_player_device(state["device"]), state["calls"], []

    def bits(call):
        (rows, copies), = call["layout"]
        raw = dev.attach(call["job_id"]).result()[0].data.meas.to_bool_array(order="little")
        shots = raw.shape[1]
        return raw.reshape(-1, shots, copies, 6).transpose(0, 2, 1, 3).reshape(-1, shots, 6)[:rows].astype(np.uint8)

    with ThreadPoolExecutor(6) as pool, tempfile.TemporaryDirectory() as folder:
        t, waiting = trainer(folder, "recorded"), [pool.submit(bits, c) for c in calls]

        def answer(step, jobs):
            digest = hashlib.sha256(str(SETUP["shots"]).encode())
            for key, _, params in jobs:
                digest.update(repr(key).encode() + np.round(np.asarray(params, float), 9).tobytes())
            assert digest.hexdigest() == calls[step]["digest"], f"job {step} carried other angles"
            got = waiting[step].result()
            waiting[step] = None
            word = got @ (1 << np.arange(6))
            counts.append(np.array([[np.bincount(h, minlength=64) for h in np.split(w, 2)] for w in word], np.uint16))
            return got

        t.answer = answer
        for _ in range(UPDATES):
            t.update(save=False)
        assert np.array_equal(t.net.W.astype(np.float16), stored("ibm_kingston").W.astype(np.float16))
    np.savez_compressed(BITS, counts=np.concatenate(counts), rows=[len(c) for c in counts], jobs=[c["job_id"] for c in calls])
    print(len(calls), "jobs with the logged angles; same final weights;", BITS.stat().st_size, "bytes")


def curve(a):
    with tempfile.TemporaryDirectory() as folder:
        t = trainer(folder, DEVICE[a.source], a.seed)
        if a.source == "qpu":
            t.answer = recording()
        log = []
        for step in range(UPDATES + 1):
            if step % 10 == 0:
                row = dict(update=step)
                for foe, who in (("random", 0), ("greedy", 1)):
                    s, _ = sp.matches((100, sp.player(t.net)), (who, sp.player()), 4000, seed=8000)
                    row[foe] = dict(score=float(s.mean()), ci=float(1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / 2000 ** 0.5))
                log.append(row)
                print(step, row["random"]["score"], row["greedy"]["score"], flush=True)
            if step < UPDATES:
                t.update(save=False)
        name = dict(qpu="ibm_kingston", sim="sim1ibm_kingston", coin="coin")[a.source] + (f"_seed{a.seed}" if a.seed else "")
        gap = float(np.abs(t.net.W - stored(name).W).max())
        assert gap < 2e-3, gap                              # the stored weights are rounded to 16 bits
    out = dict(source=a.source, seed=a.seed, gap=gap, loss=[p["loss"] for p in t.state["plies"]], log=log)
    (ROOT / f"results/shogi_curve_{name}.json").write_text(json.dumps(out, indent=1))


def replay(a):
    """All learners look at the boards of the real run; only the assignment of answers to circuits differs."""
    out = []
    with np.load(BITS) as f:
        sizes = [range(n) for n in f["rows"]]
    with tempfile.TemporaryDirectory() as folder:
        real, true = trainer(folder, "recorded"), functools.lru_cache(1)(lambda step, read=recording(): read(step, [(0, 0, sizes[step])]))
        real.answer = lambda step, jobs: true(step)
        others = []
        for k in range(20):
            (Path(folder) / str(k)).mkdir()
            t, rng = trainer(Path(folder) / str(k), "recorded"), np.random.default_rng(100 + k)
            t.answer = lambda step, jobs, rng=rng: rng.permutation(true(step))
            others.append(t)
        for _ in range(UPDATES):
            boards = copy.deepcopy(real.boards)
            real.update(save=False)
            for t in others:
                t.boards = copy.deepcopy(boards)
                t.update(save=False)
        gap = float(np.abs(real.net.W - stored("ibm_kingston").W).max())
        assert gap < 2e-3, gap                                  # as in `curve`: the stored weights are rounded to 16 bits
        for t in (real, *others):
            out.append({foe: float(sp.matches((100, sp.player(t.net)), (who, sp.player()), 4000, seed=8000)[0].mean()) for foe, who in (("random", 0), ("greedy", 1))})
            print(out[-1], flush=True)
    (ROOT / "results/shogi_replay.json").write_text(json.dumps(dict(real=out[0], shuffled=out[1:]), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["fetch", "curve", "replay"])
    ap.add_argument("source", nargs="?", default="qpu", choices=list(DEVICE))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    globals()[a.part](a)
