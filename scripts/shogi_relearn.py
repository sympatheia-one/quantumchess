"""The training on the QPU, done again from the bitstrings that IBM returned, and how strong the circuit was along the way.

    python scripts/shogi_relearn.py fetch                       # once, with the IBM account that ran the jobs; no processor time
    python scripts/shogi_relearn.py curve qpu                   # offline, from results/shogi_qpu_learning_bits.npz
    python scripts/shogi_relearn.py curve sim --seed 1          # the simulated QPU; `coin` is the control with random bits

Every job was logged with a digest of the angles it carried. `fetch` starts from the untrained weights, feeds the returned bits to
the learning rule, and checks that the angles it computes for the next job have the logged digest, 120 times. So nothing but these
bits went into the weights. Stored are the counts of the two halves of the shots, which is all the learning rule looks at.
"""
import argparse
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["fetch", "curve"])
    ap.add_argument("source", nargs="?", default="qpu", choices=list(DEVICE))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    globals()[a.part](a)
